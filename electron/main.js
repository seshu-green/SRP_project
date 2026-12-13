const { app, BrowserWindow, shell } = require("electron");
const path = require("path");
const { spawn } = require("child_process");

const APP_URL = process.env.FOODIE_URL || "http://127.0.0.1:8000";
const AUTO_START_BACKENDS = false; // set to true if you want Electron to spawn FastAPI & Django

let mainWindow = null;
let bgProcesses = [];

function startBackends() {
    if (!AUTO_START_BACKENDS) return;

    const foodDir = path.resolve(__dirname, "..", "Food");
    const pythonCmd = process.platform === "win32" ? "python" : "python3";

    const bridgeProc = spawn(pythonCmd, ["chat.py"], {
        cwd: foodDir,
        stdio: "ignore",
        windowsHide: true
    });

    const djangoProc = spawn(pythonCmd, ["manage.py", "runserver", "127.0.0.1:8000", "--noreload"], {
        cwd: foodDir,
        stdio: "ignore",
        windowsHide: true
    });

    bgProcesses.push(bridgeProc, djangoProc);
}

function stopBackends() {
    for (const proc of bgProcesses) {
        if (proc && !proc.killed) {
            proc.kill();
        }
    }
    bgProcesses = [];
}

function createWindow() {
    mainWindow = new BrowserWindow({
        width: 1200,
        height: 820,
        minWidth: 800,
        minHeight: 600,
        title: "Foodie",
        webPreferences: {
            nodeIntegration: false,
            contextIsolation: true
        }
    });

    mainWindow.loadURL(APP_URL);

    // Keep external links in system browser while opening Foodie routes inside the app
    mainWindow.webContents.setWindowOpenHandler(({ url }) => {
        if (url.startsWith(APP_URL)) {
            return { action: "allow" };
        }
        shell.openExternal(url);
        return { action: "deny" };
    });

    mainWindow.on("closed", () => {
        mainWindow = null;
    });
}

app.whenReady().then(() => {
    startBackends();
    createWindow();

    app.on("activate", () => {
        if (BrowserWindow.getAllWindows().length === 0) {
            createWindow();
        }
    });
});

app.on("window-all-closed", () => {
    stopBackends();
    if (process.platform !== "darwin") {
        app.quit();
    }
});

app.on("before-quit", () => {
    stopBackends();
});