import { contextBridge, ipcRenderer } from "electron";

contextBridge.exposeInMainWorld("aokiroShell", {
  getBridgeUrl: (): Promise<string> => ipcRenderer.invoke("aokiro:get-bridge-url"),
  setExpanded: (expanded: boolean): Promise<void> =>
    ipcRenderer.invoke("aokiro:set-expanded", expanded),
  moveBy: (dx: number, dy: number): Promise<void> =>
    ipcRenderer.invoke("aokiro:move-by", dx, dy),
  resetPosition: (): Promise<void> => ipcRenderer.invoke("aokiro:reset-position"),
});
