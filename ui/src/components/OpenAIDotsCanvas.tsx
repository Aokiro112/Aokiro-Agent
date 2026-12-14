import React, { useEffect, useRef } from "react";

export type AgentVisualState =
  | "idle"
  | "listening"
  | "thinking"
  | "tool_use"
  | "speaking"
  | "error";

interface OpenAIDotsCanvasProps {
  state: AgentVisualState;
  muted: boolean;
  rms: number;
  bands: number[];
}

interface DotPhysics {
  height: number;
  vHeight: number;
  yOffset: number;
  vY: number;
  scale: number;
  vScale: number;
  alpha: number;
}

const DOT_COUNT = 4;
const BASE_DIAMETER = 9.5;
const DOT_GAP = 8.5;

export const OpenAIDotsCanvas: React.FC<OpenAIDotsCanvasProps> = ({
  state,
  muted,
  rms,
  bands,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const liveRef = useRef({ state, muted, rms, bands });
  liveRef.current = { state, muted, rms, bands };

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dots: DotPhysics[] = Array.from({ length: DOT_COUNT }, () => ({
      height: BASE_DIAMETER,
      vHeight: 0,
      yOffset: 0,
      vY: 0,
      scale: 1,
      vScale: 0,
      alpha: 0.88,
    }));

    let rafId = 0;
    let lastTime = performance.now();

    const stepSpring = (
      val: number,
      vel: number,
      target: number,
      stiffness: number,
      damping: number,
      dt: number
    ): [number, number] => {
      const force = (target - val) * stiffness;
      const nextVel = (vel + force * dt) * Math.exp(-damping * dt);
      const nextVal = val + nextVel * dt;
      return [nextVal, nextVel];
    };

    const draw = (now: number) => {
      const dt = Math.min(0.05, Math.max(0.001, (now - lastTime) / 1000));
      lastTime = now;
      const t = now / 1000;

      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const width = canvas.clientWidth || 104;
      const height = canvas.clientHeight || 42;
      if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
        canvas.width = Math.round(width * dpr);
        canvas.height = Math.round(height * dpr);
      }

      ctx.save();
      ctx.scale(dpr, dpr);
      ctx.clearRect(0, 0, width, height);

      const { state: st, muted: isMuted, rms: levelRms, bands: rawBands } = liveRef.current;
      const centerX = width / 2;
      const centerY = height / 2;
      const totalSpan = DOT_COUNT * BASE_DIAMETER + (DOT_COUNT - 1) * DOT_GAP;
      const startX = centerX - totalSpan / 2 + BASE_DIAMETER / 2;

      for (let i = 0; i < DOT_COUNT; i++) {
        const dot = dots[i];
        const b = rawBands[i] ?? levelRms;
        // Neighbor coupling makes the 4 dots move cohesively like OpenAI voice bars
        const left = rawBands[Math.max(0, i - 1)] ?? b;
        const right = rawBands[Math.min(DOT_COUNT - 1, i + 1)] ?? b;
        const coupledBand = Math.min(1, b * 0.72 + (left + right) * 0.14 + levelRms * 0.25);

        let targetHeight = BASE_DIAMETER;
        let targetY = 0;
        let targetScale = 1;
        let targetAlpha = 0.92;

        if (isMuted) {
          targetHeight = BASE_DIAMETER * 0.84;
          targetScale = 0.88;
          targetAlpha = 0.28;
        } else if (st === "idle") {
          const wave = Math.sin(t * 2.1 - i * 0.65);
          targetHeight = BASE_DIAMETER * 0.92;
          targetY = wave * 1.15;
          targetScale = 0.96 + 0.05 * wave;
          targetAlpha = 0.78 + 0.14 * (0.5 + 0.5 * wave);
        } else if (st === "listening") {
          const idleRipple = 0.5 + 0.5 * Math.sin(t * 4.2 - i * 0.7);
          const energy = Math.max(coupledBand, 0.08 + idleRipple * 0.08);
          targetHeight = BASE_DIAMETER + energy * 20.5;
          targetScale = 1.04;
          targetAlpha = 0.98;
        } else if (st === "thinking" || st === "tool_use") {
          const phase = t * 5.6 - i * 0.72;
          const wave = Math.sin(phase);
          targetHeight = BASE_DIAMETER;
          targetY = -5.2 * wave;
          targetScale = 0.96 + 0.22 * Math.max(0, wave);
          targetAlpha = 0.68 + 0.32 * (0.5 + 0.5 * wave);
        } else if (st === "speaking") {
          const voiceMotion = Math.max(coupledBand, 0.12 + 0.08 * Math.sin(t * 7.5 + i * 1.1));
          targetHeight = BASE_DIAMETER + voiceMotion * 22.0;
          targetScale = 1.05;
          targetAlpha = 1.0;
        } else if (st === "error") {
          const pulse = 0.5 + 0.5 * Math.sin(t * 9.0);
          targetHeight = BASE_DIAMETER;
          targetScale = 1.0 + 0.12 * pulse;
          targetAlpha = 0.92;
        }

        [dot.height, dot.vHeight] = stepSpring(dot.height, dot.vHeight, targetHeight, 260, 20, dt);
        [dot.yOffset, dot.vY] = stepSpring(dot.yOffset, dot.vY, targetY, 220, 17, dt);
        [dot.scale, dot.vScale] = stepSpring(dot.scale, dot.vScale, targetScale, 240, 18, dt);
        dot.alpha += (targetAlpha - dot.alpha) * Math.min(1, dt * 12);

        const dotW = BASE_DIAMETER * dot.scale;
        const dotH = Math.max(dotW, dot.height);
        const x = startX + i * (BASE_DIAMETER + DOT_GAP) - dotW / 2;
        const y = centerY + dot.yOffset - dotH / 2;
        const radius = dotW / 2;

        ctx.save();
        ctx.globalAlpha = Math.max(0.15, Math.min(1, dot.alpha));
        if (st === "error") {
          ctx.fillStyle = "#FF6B6B";
          ctx.shadowColor = "rgba(255, 107, 107, 0.45)";
        } else if (st === "tool_use") {
          ctx.fillStyle = "#F0F7FF";
          ctx.shadowColor = "rgba(180, 220, 255, 0.45)";
        } else {
          ctx.fillStyle = "#FFFFFF";
          ctx.shadowColor = "rgba(255, 255, 255, 0.25)";
        }
        ctx.shadowBlur = st === "speaking" || st === "listening" ? 7 : 3;

        ctx.beginPath();
        ctx.roundRect(x, y, dotW, dotH, radius);
        ctx.fill();
        ctx.restore();
      }

      ctx.restore();
      rafId = requestAnimationFrame(draw);
    };

    rafId = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(rafId);
  }, []);

  return <canvas ref={canvasRef} className="dots-canvas" />;
};
