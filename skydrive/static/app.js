(() => {
  const RUN_ID = window.__SKYDRIVE_RUN_ID__ || "";
  let ws = null;
  let mode = "ik";
  let torque = true;
  let macbookAvailable = false;
  let macbookEnabled = false;
  let recordingState = { enabled: false, active: false };
  let allowReconnect = true;
  let toastTimer = null;
  const heldState = new Map(); // key -> { delayId, intervalId, streamed }

  const IK_KEYS = {
    w: { cmd: "ik_step", dx: 1, label: "W FWD" },
    s: { cmd: "ik_step", dx: -1, label: "S BACK" },
    a: { cmd: "ik_step", dy: 1, label: "A LEFT" },
    d: { cmd: "ik_step", dy: -1, label: "D RIGHT" },
    r: { cmd: "ik_step", dz: 1, label: "R UP" },
    f: { cmd: "ik_step", dz: -1, label: "F DOWN" },
    q: { cmd: "ik_step", droll: -1, label: "Q ROLL-" },
    e: { cmd: "ik_step", droll: 1, label: "E ROLL+" },
    t: { cmd: "ik_step", dpitch: 1, label: "T PITCH+" },
    g: { cmd: "ik_step", dpitch: -1, label: "G PITCH-" },
    j: { cmd: "ik_step", dgrip: 1, label: "J OPEN" },
    k: { cmd: "ik_step", dgrip: -1, label: "K CLOSE" },
    o: { cmd: "set_gripper", value: 85, label: "O FULL OPEN" },
    c: { cmd: "set_gripper", value: 5, label: "C SHUT" },
  };

  const JOINT_KEYS = {
    a: { cmd: "joint_step", joint: "shoulder_pan", dir: 1, label: "PAN+" },
    d: { cmd: "joint_step", joint: "shoulder_pan", dir: -1, label: "PAN-" },
    w: { cmd: "joint_step", joint: "shoulder_lift", dir: 1, label: "LIFT+" },
    s: { cmd: "joint_step", joint: "shoulder_lift", dir: -1, label: "LIFT-" },
    r: { cmd: "joint_step", joint: "elbow_flex", dir: 1, label: "ELBOW+" },
    f: { cmd: "joint_step", joint: "elbow_flex", dir: -1, label: "ELBOW-" },
    t: { cmd: "joint_step", joint: "wrist_flex", dir: 1, label: "WFLEX+" },
    g: { cmd: "joint_step", joint: "wrist_flex", dir: -1, label: "WFLEX-" },
    q: { cmd: "joint_step", joint: "wrist_roll", dir: -1, label: "WROLL-" },
    e: { cmd: "joint_step", joint: "wrist_roll", dir: 1, label: "WROLL+" },
    j: { cmd: "joint_step", joint: "gripper", dir: 1, label: "GRIP+" },
    k: { cmd: "joint_step", joint: "gripper", dir: -1, label: "GRIP-" },
  };

  function showToast(text, kind = "info", durationMs = 1100) {
    const el = document.getElementById("toast");
    if (!el) return;
    el.textContent = text;
    el.className = `toast toast-${kind}`;
    clearTimeout(toastTimer);
    if (durationMs > 0) {
      toastTimer = setTimeout(() => el.classList.add("hidden"), durationMs);
    }
  }

  function flashButton(id) {
    const el = document.getElementById(id);
    if (!el) return;
    el.classList.add("pressed");
    clearTimeout(el._flashTimer);
    el._flashTimer = setTimeout(() => el.classList.remove("pressed"), 180);
  }

  function send(payload) {
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify(payload));
      return true;
    }
    return false;
  }

  function syncMacbookPanel(enabled, available) {
    const btn = document.getElementById("btn-macbook-cam");
    const panel = document.getElementById("panel-macbook");
    const grid = document.getElementById("cameras-grid");
    const img = document.getElementById("img-macbook");
    if (!btn || !panel || !grid || !img) return;

    macbookAvailable = available;
    const prevEnabled = macbookEnabled;
    macbookEnabled = available && enabled;

    btn.disabled = false;
    btn.textContent = macbookEnabled ? "MACBOOK CAM: ON" : "MACBOOK CAM: OFF";
    btn.classList.toggle("active", macbookEnabled);

    panel.classList.toggle("hidden", !macbookEnabled);
    grid.classList.toggle("three-cams", macbookEnabled);

    if (macbookEnabled && (!prevEnabled || !img.getAttribute("src"))) {
      img.src = `/stream/macbook?t=${Date.now()}`;
    } else if (!macbookEnabled && img.getAttribute("src")) {
      img.removeAttribute("src");
    }
  }

  function setGuideVisible(visible) {
    const modal = document.getElementById("guide-modal");
    const btn = document.getElementById("btn-guide");
    if (!modal || !btn) return;
    modal.classList.toggle("hidden", !visible);
    btn.classList.toggle("active", visible);
  }

  function triggerStop() {
    stopAllHolds();
    flashButton("btn-stop");
    if (send({ cmd: "stop" })) {
      showToast("STOPPED", "warn", 1000);
    } else {
      showToast("OFFLINE — STOP NOT SENT", "danger", 1800);
    }
  }

  function triggerHome() {
    stopAllHolds();
    flashButton("btn-home");
    if (send({ cmd: "home" })) {
      showToast("MOVING TO HOME", "info", 1000);
    } else {
      showToast("OFFLINE", "danger", 1500);
    }
  }

  function triggerPark() {
    stopAllHolds();
    flashButton("btn-park");
    if (send({ cmd: "park" })) {
      showToast("PARKING ARM", "info", 1200);
    } else {
      showToast("OFFLINE", "danger", 1500);
    }
  }

  function formatDuration(sec) {
    const s = Math.max(0, Math.floor(Number(sec) || 0));
    const m = Math.floor(s / 60);
    const r = s % 60;
    return `${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
  }

  function setQuitModalVisible(visible) {
    const modal = document.getElementById("quit-modal");
    if (!modal) return;
    if (visible) {
      const summary = document.getElementById("quit-summary");
      if (summary) {
        const dur = formatDuration(recordingState.duration_s);
        const cams = Object.keys(recordingState.cameras || {}).join(", ") || "telemetry";
        const name = recordingState.session_name || "current session";
        summary.textContent = `Save recordings/${name} (${dur} · ${cams}) before parking the arm and quitting?`;
      }
    }
    modal.classList.toggle("hidden", !visible);
  }

  function finalizeQuit(keepRecording) {
    setQuitModalVisible(false);
    stopAllHolds();
    allowReconnect = false;
    flashButton("btn-quit");
    const payload = { cmd: "quit" };
    if (typeof keepRecording === "boolean") {
      payload.keep_recording = keepRecording;
    }
    send(payload);
    const msg =
      keepRecording === false
        ? "DISCARDING RECORDING, PARKING ARM & SHUTTING DOWN — SAFE TO CLOSE TAB"
        : "SAVING RECORDING, PARKING ARM & SHUTTING DOWN — SAFE TO CLOSE TAB";
    showToast(msg, "warn", 0);
    setTimeout(() => {
      try { window.close(); } catch (_) {}
    }, 350);
  }

  function triggerQuit() {
    stopAllHolds();
    flashButton("btn-quit");
    if (recordingState && recordingState.enabled) {
      send({ cmd: "stop" });
      setQuitModalVisible(true);
    } else {
      finalizeQuit(undefined);
    }
  }

  function flashKey(key) {
    const scope = mode === "ik" ? "#controls-ik" : "#controls-joint";
    document.querySelectorAll(`${scope} .key-btn[data-key="${key}"]`).forEach((btn) => {
      btn.classList.add("pressed");
      clearTimeout(btn._flashTimer);
      btn._flashTimer = setTimeout(() => btn.classList.remove("pressed"), 140);
    });
  }

  function fireKey(key, scale = 1.0) {
    const map = mode === "ik" ? IK_KEYS : JOINT_KEYS;
    const base = map[key];
    if (!base) return false;
    flashKey(key);
    if (scale === 1.0) {
      send(base);
    } else if (base.cmd === "ik_step") {
      const scaled = { cmd: "ik_step", label: base.label };
      for (const f of ["dx", "dy", "dz", "dpitch", "droll", "dgrip"]) {
        if (base[f] !== undefined) scaled[f] = base[f] * scale;
      }
      send(scaled);
    } else if (base.cmd === "joint_step") {
      send({ ...base, dir: base.dir * scale });
    } else {
      send(base);
    }
    return true;
  }

  function startHold(key) {
    if (heldState.has(key)) return;
    // Immediate granular nudge on keydown (t = 0 ms)
    if (!fireKey(key, 1.0)) return;
    const entry = { delayId: null, intervalId: null, streamed: false };
    // Non-repeatable full open/shut commands don't stream on hold
    if (mode === "ik" && (key === "o" || key === "c")) {
      heldState.set(key, entry);
      return;
    }
    // After 110 ms hold, stream smooth 25 Hz micro-steps (0.4x per 40 ms) for the exact hold duration
    entry.delayId = setTimeout(() => {
      entry.streamed = true;
      fireKey(key, 0.4);
      entry.intervalId = setInterval(() => fireKey(key, 0.4), 40);
    }, 110);
    heldState.set(key, entry);
  }

  function stopHold(key) {
    const entry = heldState.get(key);
    if (!entry) return;
    if (entry.delayId !== null) clearTimeout(entry.delayId);
    if (entry.intervalId !== null) clearInterval(entry.intervalId);
    heldState.delete(key);
    // If the user was holding (not a quick tap), stop cleanly on release with zero coasting
    if (entry.streamed && heldState.size === 0) {
      send({ cmd: "release_hold" });
    }
  }

  function stopAllHolds() {
    let anyStreamed = false;
    for (const entry of heldState.values()) {
      if (entry.delayId !== null) clearTimeout(entry.delayId);
      if (entry.intervalId !== null) clearInterval(entry.intervalId);
      if (entry.streamed) anyStreamed = true;
    }
    heldState.clear();
    if (anyStreamed) {
      send({ cmd: "release_hold" });
    }
  }

  function connectWS() {
    if (!allowReconnect) return;
    const proto = location.protocol === "https:" ? "wss" : "ws";
    ws = new WebSocket(`${proto}://${location.host}/ws`);
    ws.onopen = () => {
      send({ cmd: "hello", ui: true, run_id: RUN_ID });
    };
    ws.onmessage = (ev) => {
      try {
        renderState(JSON.parse(ev.data));
      } catch (_) {}
    };
    ws.onclose = (ev) => {
      stopAllHolds();
      const badge = document.getElementById("conn-badge");
      badge.textContent = "OFFLINE";
      badge.className = "badge badge-off";
      if (ev.code === 4001) {
        allowReconnect = false;
        showToast("OLD SESSION — RELOAD OR CLOSE TAB", "danger", 0);
        return;
      }
      if (allowReconnect) {
        setTimeout(connectWS, 800);
      }
    };
  }

  function renderState(s) {
    const nextMode = s.mode || "ik";
    if (nextMode !== mode) {
      stopAllHolds();
      mode = nextMode;
    }
    const nextTorque = Boolean(s.torque);
    if (nextTorque !== torque) {
      stopAllHolds();
      torque = nextTorque;
    }

    const badge = document.getElementById("conn-badge");
    if (!s.connected) {
      badge.textContent = "OFFLINE";
      badge.className = "badge badge-off";
    } else if (s.mock) {
      badge.textContent = "SIM";
      badge.className = "badge badge-sim";
    } else {
      badge.textContent = "LIVE";
      badge.className = "badge badge-live";
    }

    const motionBadge = document.getElementById("motion-badge");
    if (!s.connected || !torque) {
      motionBadge.textContent = "IDLE";
      motionBadge.className = "badge badge-idle";
    } else if (s.moving) {
      motionBadge.textContent = "MOVING";
      motionBadge.className = "badge badge-moving";
    } else {
      motionBadge.textContent = "SETTLED";
      motionBadge.className = "badge badge-settled";
    }

    const statusEl = document.getElementById("status-msg");
    statusEl.textContent = s.status || "";
    statusEl.className =
      "status-text" + (/LIMIT|ERR|OFF|STOP|FLOOR|LAG|FAULT|RELAX|CLAMP|CONTACT/.test(s.status || "") ? " warn" : "");

    document.getElementById("btn-mode-ik").classList.toggle("active", mode === "ik");
    document.getElementById("btn-mode-joint").classList.toggle("active", mode === "joint");
    document.getElementById("controls-ik").classList.toggle("hidden", mode !== "ik");
    document.getElementById("controls-joint").classList.toggle("hidden", mode !== "joint");

    document.querySelectorAll("[data-step]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.step === s.step_level);
    });

    const tBtn = document.getElementById("btn-torque");
    tBtn.textContent = torque ? "TORQUE: ON" : "TORQUE: OFF";
    tBtn.className = "action-btn " + (torque ? "action-on" : "action-off");

    const mb = s.cameras && s.cameras.macbook;
    syncMacbookPanel(Boolean(mb && mb.enabled), Boolean(mb));

    recordingState = s.recording || { enabled: false, active: false };
    const recBadge = document.getElementById("rec-badge");
    if (recBadge) {
      if (recordingState.active) {
        recBadge.textContent = `● REC ${formatDuration(recordingState.duration_s)}`;
        recBadge.classList.remove("hidden");
      } else {
        recBadge.classList.add("hidden");
      }
    }

    if (s.ee) {
      document.getElementById("t-x").textContent = `${s.ee.x_mm.toFixed(0)}mm`;
      document.getElementById("t-y").textContent = `${s.ee.y_mm.toFixed(0)}mm`;
      document.getElementById("t-z").textContent = `${s.ee.z_mm.toFixed(0)}mm`;
      document.getElementById("t-pitch").textContent = `${s.ee.pitch_deg.toFixed(0)}°`;
      document.getElementById("t-roll").textContent = `${s.ee.roll_deg.toFixed(0)}°`;
      document.getElementById("t-grip").textContent = `${s.ee.grip_pct.toFixed(0)}%`;
    }

    if (s.joints) {
      document.getElementById("j-pan").textContent = `${s.joints.shoulder_pan.toFixed(0)}°`;
      document.getElementById("j-lift").textContent = `${s.joints.shoulder_lift.toFixed(0)}°`;
      document.getElementById("j-elbow").textContent = `${s.joints.elbow_flex.toFixed(0)}°`;
      document.getElementById("j-wflex").textContent = `${s.joints.wrist_flex.toFixed(0)}°`;
      document.getElementById("j-wroll").textContent = `${s.joints.wrist_roll.toFixed(0)}°`;
      document.getElementById("j-grip").textContent = `${s.joints.gripper.toFixed(0)}%`;
    }
  }

  // Keyboard bindings (intentionally avoids Esc — reserved by OpenAI Skydive)
  window.addEventListener("keydown", (ev) => {
    if (ev.metaKey || ev.ctrlKey || ev.altKey) return;
    if (ev.repeat) return;
    const k = ev.key.toLowerCase();
    if (k === "1") { send({ cmd: "set_step_level", level: "fine" }); return; }
    if (k === "2") { send({ cmd: "set_step_level", level: "med" }); return; }
    if (k === "3") { send({ cmd: "set_step_level", level: "coarse" }); return; }
    if (k === "m") { stopAllHolds(); send({ cmd: "set_mode", mode: mode === "ik" ? "joint" : "ik" }); return; }
    if (k === "h") { triggerHome(); return; }
    if (k === "p") { triggerPark(); return; }
    if (k === "x") { triggerStop(); return; }
    if (IK_KEYS[k] || JOINT_KEYS[k]) {
      ev.preventDefault();
      startHold(k);
    }
  });

  window.addEventListener("keyup", (ev) => stopHold(ev.key.toLowerCase()));
  window.addEventListener("blur", stopAllHolds);
  window.addEventListener("pagehide", () => {
    stopAllHolds();
    try {
      navigator.sendBeacon(`/api/closing?run_id=${encodeURIComponent(RUN_ID)}`);
    } catch (_) {}
    if (ws && ws.readyState === WebSocket.OPEN) {
      try { ws.close(1000, "pagehide"); } catch (_) {}
    }
  });
  window.addEventListener("pageshow", (ev) => {
    if (ev.persisted && allowReconnect && (!ws || ws.readyState !== WebSocket.OPEN)) {
      connectWS();
    }
  });
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) stopAllHolds();
  });

  // Mouse/pointer bindings on key buttons (single click = 1 step, hold = repeat)
  document.querySelectorAll(".key-btn[data-key]").forEach((btn) => {
    const k = btn.dataset.key;
    btn.addEventListener("pointerdown", (ev) => {
      ev.preventDefault();
      startHold(k);
    });
    const end = () => stopHold(k);
    btn.addEventListener("pointerup", end);
    btn.addEventListener("pointerleave", end);
    btn.addEventListener("pointercancel", end);
  });

  document.querySelectorAll("[data-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      stopAllHolds();
      send({ cmd: "set_mode", mode: btn.dataset.mode });
    });
  });

  document.querySelectorAll("[data-step]").forEach((btn) => {
    btn.addEventListener("click", () => send({ cmd: "set_step_level", level: btn.dataset.step }));
  });

  document.getElementById("btn-home").addEventListener("click", triggerHome);
  document.getElementById("btn-park").addEventListener("click", triggerPark);
  document.getElementById("btn-stop").addEventListener("click", triggerStop);
  document.getElementById("btn-quit").addEventListener("click", triggerQuit);
  document.getElementById("btn-quit-keep").addEventListener("click", () => finalizeQuit(true));
  document.getElementById("btn-quit-discard").addEventListener("click", () => finalizeQuit(false));
  document.getElementById("btn-quit-cancel").addEventListener("click", () => setQuitModalVisible(false));
  document.getElementById("quit-modal").addEventListener("click", (ev) => {
    if (ev.target === ev.currentTarget) setQuitModalVisible(false);
  });
  document.getElementById("btn-torque").addEventListener("click", () => {
    stopAllHolds();
    send({ cmd: "set_torque", enabled: !torque });
  });
  document.getElementById("btn-macbook-cam").addEventListener("click", () => {
    const next = !macbookEnabled;
    send({ cmd: "set_cam_enabled", cam: "macbook", enabled: next });
    showToast(next ? "ENABLING MACBOOK CAMERA..." : "MACBOOK CAMERA OFF", "info", 1000);
  });
  document.getElementById("btn-guide").addEventListener("click", () => {
    const modal = document.getElementById("guide-modal");
    setGuideVisible(modal.classList.contains("hidden"));
  });
  document.getElementById("btn-guide-close").addEventListener("click", () => setGuideVisible(false));
  document.getElementById("guide-modal").addEventListener("click", (ev) => {
    if (ev.target === ev.currentTarget) setGuideVisible(false);
  });
  document.querySelectorAll("[data-rotate]").forEach((btn) => {
    btn.addEventListener("click", () => send({ cmd: "rotate_cam", cam: btn.dataset.rotate }));
  });
  document.getElementById("btn-reticle").addEventListener("click", (ev) => {
    const on = ev.currentTarget.classList.toggle("active");
    document.getElementById("reticle").classList.toggle("hidden", !on);
  });

  connectWS();
})();
