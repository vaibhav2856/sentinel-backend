/**
 * Browser camera bridge for SENTINEL 3D.
 * Import this in the existing React/Vite frontend; do not place camera capture in Python.
 */
export function createSentinelCameraBridge(apiBase = "") {
  let stream = null;
  let timer = null;
  let inFlight = false;
  let video = null;
  let canvas = null;
  let context = null;
  let cameraName = "rgb";

  async function sendFrame() {
    if (!video || !context || inFlight || video.readyState < 2) return;
    inFlight = true;
    try {
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      context.drawImage(video, 0, 0, canvas.width, canvas.height);
      const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.72));
      if (!blob) return;
      const response = await fetch(`${apiBase}/api/frame/${cameraName}`, {
        method: "POST",
        headers: { "Content-Type": "image/jpeg" },
        body: blob,
      });
      if (!response.ok) {
        const detail = await response.text();
        throw new Error(`Frame upload failed (${response.status}): ${detail}`);
      }
    } finally {
      inFlight = false;
    }
  }

  return {
    async start(videoElement, camera = "rgb", options = {}) {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error("This browser does not support camera access. Use a current browser over HTTPS.");
      }
      cameraName = camera;
      video = videoElement;
      canvas = document.createElement("canvas");
      context = canvas.getContext("2d", { alpha: false });

      const startResponse = await fetch(`${apiBase}/api/start`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ [`${camera}_source`]: "browser", voice_enabled: false }),
      });
      if (!startResponse.ok) {
        throw new Error(`Could not start SENTINEL (${startResponse.status}): ${await startResponse.text()}`);
      }

      stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: options.width || 1280 },
          height: { ideal: options.height || 720 },
          facingMode: options.facingMode || "user",
        },
        audio: false,
      });
      video.srcObject = stream;
      video.playsInline = true;
      await video.play();

      // 4 frames/second is a sensible initial cloud inference rate; adjust to your GPU capacity.
      timer = window.setInterval(() => {
        sendFrame().catch((error) => console.error("SENTINEL camera:", error));
      }, options.intervalMs || 250);
      await sendFrame();
    },

    async stop(stopEngine = true) {
      if (timer !== null) window.clearInterval(timer);
      timer = null;
      if (stream) stream.getTracks().forEach((track) => track.stop());
      stream = null;
      if (video) video.srcObject = null;
      if (stopEngine) {
        await fetch(`${apiBase}/api/stop`, { method: "POST" }).catch(() => {});
      }
    },
  };
}

/** Poll this from the dashboard to refresh the annotated image. */
export async function fetchSentinelSnapshot(apiBase = "", camera = "rgb") {
  const response = await fetch(`${apiBase}/api/snapshot/${camera}?t=${Date.now()}`, { cache: "no-store" });
  if (response.status === 204) return null;
  if (!response.ok) throw new Error(`Snapshot failed: ${response.status}`);
  return URL.createObjectURL(await response.blob());
}


/** Speak new unknown-person events on the device running the dashboard. */
export function startSentinelVoiceAlerts(apiBase = "", pollMs = 1500) {
  let timer = null;
  let initialised = false;
  let seen = new Set();

  async function poll() {
    try {
      const response = await fetch(`${apiBase}/api/events?limit=30`, { cache: "no-store" });
      if (!response.ok) return;
      const rows = (await response.json()).events || [];
      const keys = rows.map((row) => [row["Date and Time"], row.Event, row["Track ID"]].join("|"));
      if (!initialised) {
        seen = new Set(keys);
        initialised = true;
        return;
      }
      for (let i = rows.length - 1; i >= 0; i--) {
        const row = rows[i];
        const key = keys[i];
        if (seen.has(key)) continue;
        seen.add(key);
        if (row.Event === "Unknown person detected" && "speechSynthesis" in window) {
          const utterance = new SpeechSynthesisUtterance("Alert. Unknown person detected.");
          window.speechSynthesis.speak(utterance);
        }
      }
      if (seen.size > 500) seen = new Set([...seen].slice(-250));
    } catch (error) {
      console.warn("SENTINEL voice alerts:", error);
    }
  }

  poll();
  timer = window.setInterval(poll, pollMs);
  return () => { if (timer !== null) window.clearInterval(timer); };
}
