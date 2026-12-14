import { app, BrowserWindow, globalShortcut, ipcMain, screen } from "electron";
import { execFile } from "child_process";
import path from "path";
import { promisify } from "util";

const execFileAsync = promisify(execFile);

app.setName("aokiro-dots-ui");

// Wayland Ozone + crisp transparent compositing on Hyprland/NVIDIA
app.commandLine.appendSwitch("enable-features", "UseOzonePlatform");
app.commandLine.appendSwitch("ozone-platform-hint", "auto");
app.commandLine.appendSwitch("disable-features", "Vulkan");
app.commandLine.appendSwitch("use-gl", "angle");
app.commandLine.appendSwitch("use-angle", "gl");
app.commandLine.appendSwitch("ignore-gpu-blocklist");

const HYPR_CLASS_MATCH = "^(aokiro-dots|aokiro-dots-ui)$";
const HYPR_WIN_SEL = "class:^(aokiro-dots|aokiro-dots-ui)$";

const BRIDGE_URL = process.env.AOKIRO_BRIDGE_URL || "http://127.0.0.1:8766";
const COMPACT_W = 168;
const COMPACT_H = 54;
const EXPANDED_W = 320;
const EXPANDED_H = 104;
const TOP_MARGIN = 14;

let mainWindow: BrowserWindow | null = null;
let monitorX = 0;
let monitorY = 0;
let monitorW = 1920;
let monitorH = 1080;
let monitorReservedTop = 40;
let userMoved = false;
let didInitialSync = false;
let anchorX = 876;
let anchorY = 54;
let currentW = COMPACT_W;
let currentH = COMPACT_H;
let settleTimers: NodeJS.Timeout[] = [];

function clearSettleTimers(): void {
  for (const t of settleTimers) clearTimeout(t);
  settleTimers = [];
}

async function hyprctl(args: string[]): Promise<string> {
  try {
    const { stdout } = await execFileAsync("hyprctl", args, { timeout: 1500 });
    return stdout;
  } catch {
    return "";
  }
}

async function refreshFocusedMonitor(): Promise<void> {
  const raw = await hyprctl(["monitors", "-j"]);
  if (raw) {
    try {
      const mons = JSON.parse(raw) as Array<{
        x: number;
        y: number;
        width: number;
        height?: number;
        reserved?: [number, number, number, number];
        focused?: boolean;
      }>;
      const mon = mons.find((m) => m.focused) || mons[0];
      if (mon) {
        monitorX = mon.x || 0;
        monitorY = mon.y || 0;
        monitorW = mon.width || 1920;
        monitorH = mon.height || 1080;
        const topInset = Array.isArray(mon.reserved) ? Number(mon.reserved[1] || 0) : 0;
        monitorReservedTop = Math.max(topInset, 40);
        return;
      }
    } catch {
      // Fallback to Electron screen API below
    }
  }
  const primary = screen.getPrimaryDisplay();
  monitorX = primary.workArea.x ?? primary.bounds.x;
  monitorY = primary.bounds.y;
  monitorW = primary.bounds.width;
  monitorH = primary.bounds.height;
  monitorReservedTop = Math.max(primary.workArea.y - primary.bounds.y, 40);
}

async function applyHyprlandPinRules(): Promise<void> {
  await refreshFocusedMonitor();
  const x = monitorX + Math.round((monitorW - COMPACT_W) / 2);
  const y = monitorY + monitorReservedTop + TOP_MARGIN;
  anchorX = x;
  anchorY = y;
  await hyprctl([
    "eval",
    `hl.window_rule({ match = { class = '${HYPR_CLASS_MATCH}' }, float = true, pin = true, no_initial_focus = true, border_size = 0, no_shadow = true, rounding = 24, move = { ${x}, ${y} } })`,
  ]);
}

async function applyTopAnchorPosition(w: number): Promise<void> {
  if (!mainWindow || mainWindow.isDestroyed() || userMoved) return;
  const x = monitorX + Math.round((monitorW - w) / 2);
  const y = monitorY + monitorReservedTop + TOP_MARGIN;
  anchorX = x;
  anchorY = y;
  await hyprctl([
    "dispatch",
    `hl.dsp.window.move({ x = ${x}, y = ${y}, "exact", window = '${HYPR_WIN_SEL}' })`,
  ]);
  await hyprctl([
    "dispatch",
    `hl.dsp.window.alter_zorder({ mode = "top", window = '${HYPR_WIN_SEL}' })`,
  ]);
}

async function ensureWindowPinnedAndSized(w: number, h: number): Promise<void> {
  currentW = w;
  currentH = h;

  if (mainWindow && !mainWindow.isDestroyed()) {
    clearSettleTimers();
    mainWindow.setAlwaysOnTop(true, "screen-saver");
    mainWindow.setMinimumSize(w, h);
    mainWindow.setMaximumSize(w, h);
    mainWindow.setSize(w, h);
    if (!userMoved) {
      await refreshFocusedMonitor();
      await hyprctl([
        "dispatch",
        `hl.dsp.window.resize({ x = ${w}, y = ${h}, "exact", window = '${HYPR_WIN_SEL}' })`,
      ]);
      await applyTopAnchorPosition(w);
      // Re-anchor after Wayland asynchronously commits resized buffer so top edge never drifts behind Waybar
      settleTimers.push(setTimeout(() => void applyTopAnchorPosition(w), 90));
      settleTimers.push(setTimeout(() => void applyTopAnchorPosition(w), 240));
      settleTimers.push(setTimeout(() => void applyTopAnchorPosition(w), 600));
    } else {
      await hyprctl([
        "dispatch",
        `hl.dsp.window.resize({ x = ${w}, y = ${h}, "exact", window = '${HYPR_WIN_SEL}' })`,
      ]);
      await hyprctl([
        "dispatch",
        `hl.dsp.window.alter_zorder({ mode = "top", window = '${HYPR_WIN_SEL}' })`,
      ]);
    }
  }
}

async function syncAfterShow(): Promise<void> {
  didInitialSync = true;
  for (let i = 0; i < 25; i++) {
    const clientsRaw = await hyprctl(["clients", "-j"]);
    if (clientsRaw) {
      try {
        const clients = JSON.parse(clientsRaw) as Array<{ class?: string; pinned?: boolean; floating?: boolean }>;
        const self = clients.find((c) => (c.class || "").toLowerCase().includes("aokiro-dots"));
        if (self) {
          if (!self.pinned) {
            await hyprctl([
              "dispatch",
              `hl.dsp.window.pin({ window = '${HYPR_WIN_SEL}' })`,
            ]);
          }
          await ensureWindowPinnedAndSized(currentW, currentH);
          settleTimers.push(
            setTimeout(() => {
              if (!userMoved) void applyTopAnchorPosition(currentW);
            }, 900)
          );
          return;
        }
      } catch {
        // Retry until window maps
      }
    }
    await new Promise((r) => setTimeout(r, 80));
  }
}

function createWindow(): void {
  const initialX = monitorX + Math.round((monitorW - COMPACT_W) / 2);
  mainWindow = new BrowserWindow({
    width: COMPACT_W,
    height: COMPACT_H,
    minWidth: COMPACT_W,
    minHeight: COMPACT_H,
    x: initialX,
    y: monitorY + monitorReservedTop + TOP_MARGIN,
    transparent: true,
    frame: false,
    hasShadow: false,
    resizable: true,
    alwaysOnTop: true,
    skipTaskbar: true,
    focusable: false,
    backgroundColor: "#00000000",
    show: false,
    webPreferences: {
      preload: path.join(__dirname, "preload.js"),
      contextIsolation: true,
      nodeIntegration: false,
    },
  });

  mainWindow.setAlwaysOnTop(true, "screen-saver");

  const devUrl = process.env.VITE_DEV_SERVER_URL;
  if (devUrl) {
    void mainWindow.loadURL(devUrl);
  } else {
    void mainWindow.loadFile(path.join(__dirname, "..", "dist", "index.html"));
  }

  mainWindow.once("ready-to-show", () => {
    if (!mainWindow || mainWindow.isDestroyed()) return;
    mainWindow.showInactive();
    void syncAfterShow();
  });

  mainWindow.webContents.on("did-finish-load", () => {
    if (!didInitialSync) {
      mainWindow?.showInactive();
      void syncAfterShow();
    }
  });

  mainWindow.on("closed", () => {
    mainWindow = null;
  });
}

app.whenReady().then(async () => {
  await applyHyprlandPinRules();
  createWindow();

  globalShortcut.register("Alt+A", async () => {
    if (mainWindow && !mainWindow.isVisible()) {
      mainWindow.showInactive();
      void syncAfterShow();
    }
    try {
      await fetch(`${BRIDGE_URL}/trigger`, { method: "POST" });
    } catch {
      // Bridge offline
    }
  });

  globalShortcut.register("Control+Shift+Space", async () => {
    try {
      await fetch(`${BRIDGE_URL}/stop`, { method: "POST" });
    } catch {
      // Bridge offline
    }
  });

  globalShortcut.register("Alt+Shift+A", () => {
    if (!mainWindow) return;
    if (mainWindow.isVisible()) {
      mainWindow.hide();
    } else {
      mainWindow.showInactive();
      void syncAfterShow();
    }
  });

  ipcMain.handle("aokiro:get-bridge-url", () => BRIDGE_URL);
  ipcMain.handle("aokiro:set-expanded", async (_ev, expanded: boolean) => {
    if (expanded) {
      await ensureWindowPinnedAndSized(EXPANDED_W, EXPANDED_H);
    } else {
      await ensureWindowPinnedAndSized(COMPACT_W, COMPACT_H);
    }
  });
  ipcMain.handle("aokiro:move-by", async (_ev, dx: number, dy: number) => {
    if (!mainWindow || mainWindow.isDestroyed()) return;
    if (Math.hypot(dx, dy) < 1) return;
    userMoved = true;
    const minY = monitorY + monitorReservedTop + 6;
    const maxX = monitorX + monitorW - currentW - 6;
    const maxY = monitorY + monitorH - currentH - 6;
    anchorX = Math.max(monitorX + 6, Math.min(maxX, Math.round(anchorX + dx)));
    anchorY = Math.max(minY, Math.min(maxY, Math.round(anchorY + dy)));
    await hyprctl([
      "dispatch",
      `hl.dsp.window.move({ x = ${anchorX}, y = ${anchorY}, "exact", window = '${HYPR_WIN_SEL}' })`,
    ]);
  });
  ipcMain.handle("aokiro:reset-position", async () => {
    userMoved = false;
    await refreshFocusedMonitor();
    await ensureWindowPinnedAndSized(currentW, currentH);
  });
});

app.on("will-quit", () => {
  globalShortcut.unregisterAll();
});

app.on("window-all-closed", () => {
  if (process.platform !== "darwin") app.quit();
});
