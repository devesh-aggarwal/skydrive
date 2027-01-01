(() => {
  const RUN_ID = window.__SKYDRIVE_RUN_ID__ || "";
  let ws = null;
  let torque = true;
  let extraCam = "off"; // "off" | "macbook" | "iphone"
  let pianoMode = false;
  let whiteDepthMm = 36;
  let blackDepthMm = 24;
  let camsSwapped = false;
  let reticleOn = true;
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

  function syncCamLabels() {
    const tFixed = document.getElementById("title-fixed");
    const tHand = document.getElementById("title-handeye");
    const btnRetFixed = document.getElementById("btn-reticle-fixed");
    const btnRetHand = document.getElementById("btn-reticle-handeye");
    const retFixed = document.getElementById("reticle-fixed");
    const retHand = document.getElementById("reticle-handeye");
    if (!tFixed || !tHand) return;

    tFixed.textContent = camsSwapped ? "HAND-EYE" : "OVERHEAD";
    tHand.textContent = camsSwapped ? "OVERHEAD" : "HAND-EYE";

    // Keep crosshair toggle & overlay on whichever panel is labeled HAND-EYE
    btnRetFixed.classList.toggle("hidden", !camsSwapped);
    btnRetHand.classList.toggle("hidden", camsSwapped);
    btnRetFixed.classList.toggle("active", reticleOn);
    btnRetHand.classList.toggle("active", reticleOn);
    retFixed.classList.toggle("hidden", !(camsSwapped && reticleOn));
    retHand.classList.toggle("hidden", !(!camsSwapped && reticleOn));
  }

  function syncExtraCamPanel(camerasObj) {
    const panel = document.getElementById("panel-extra");
    const title = document.getElementById("title-extra");
    const rotBtn = document.getElementById("btn-rotate-extra");
    const grid = document.getElementById("cameras-grid");
    const img = document.getElementById("img-extra");
    if (!panel || !title || !rotBtn || !grid || !img) return;

    const mbOn = Boolean(camerasObj && camerasObj.macbook && camerasObj.macbook.enabled);
    const ipOn = Boolean(camerasObj && camerasObj.iphone && camerasObj.iphone.enabled);
    const nextExtra = ipOn ? "iphone" : (mbOn ? "macbook" : "off");
    const changed = nextExtra !== extraCam;
    extraCam = nextExtra;

    document.querySelectorAll("[data-extra-cam]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.extraCam === extraCam);
    });

    const active = extraCam !== "off";
    panel.classList.toggle("hidden", !active);
    grid.classList.toggle("three-cams", active);

    if (active) {
      title.textContent = extraCam === "iphone" ? "IPHONE (CONTINUITY)" : "MACBOOK";
      rotBtn.dataset.rotate = extraCam;
      if (changed || !img.getAttribute("src")) {
        img.src = `/stream/${extraCam}?t=${Date.now()}`;
      }
    } else if (img.getAttribute("src")) {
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

  function triggerStop() {
    stopAllHolds();
    flashButton("btn-stop");
    if (send({ cmd: "stop" })) {
      showToast("STOPPED", "warn", 1000);
    } else {
      showToast("OFFLINE — STOP NOT SENT", "danger", 1800);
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
    document.querySelectorAll(`#controls-ik .key-btn[data-key="${key}"]`).forEach((btn) => {
      btn.classList.add("pressed");
      clearTimeout(btn._flashTimer);
      btn._flashTimer = setTimeout(() => btn.classList.remove("pressed"), 140);
    });
  }

  function fireKey(key, scale = 1.0) {
    const base = IK_KEYS[key];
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
    if (key === "o" || key === "c") {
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
      const motionBadge = document.getElementById("motion-badge");
      if (motionBadge) {
        motionBadge.textContent = "OFFLINE";
        motionBadge.className = "badge badge-off";
      }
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
    const nextTorque = Boolean(s.torque);
    if (nextTorque !== torque) {
      stopAllHolds();
      torque = nextTorque;
    }

    const motionBadge = document.getElementById("motion-badge");
    const statusText = String(s.status || "");
    const isFault = /ERR|FAULT|OVERHEAT/.test(statusText);
    const isWarn = /LIMIT|CONTACT|LAG|FLOOR|LIFT|LOCKED|DISABLED|CALIBRATE|STOPPED|WAIT|TIMEOUT|FULL/.test(statusText);

    if (!s.connected) {
      motionBadge.textContent = isFault ? statusText : "OFFLINE";
      motionBadge.className = "badge badge-off";
    } else if (isFault) {
      motionBadge.textContent = statusText;
      motionBadge.className = "badge badge-off";
    } else if (!torque) {
      motionBadge.textContent = "TORQUE OFF";
      motionBadge.className = "badge badge-off";
    } else if (isWarn) {
      motionBadge.textContent = statusText;
      motionBadge.className = "badge badge-moving";
    } else if (s.moving) {
      motionBadge.textContent = "MOVING";
      motionBadge.className = "badge badge-moving";
    } else {
      motionBadge.textContent = "SETTLED";
      motionBadge.className = "badge badge-settled";
    }

    document.querySelectorAll("[data-step]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.step === s.step_level);
    });

    const tBtn = document.getElementById("btn-torque");
    tBtn.textContent = torque ? "TORQUE: ON" : "TORQUE: OFF";
    tBtn.className = "action-btn " + (torque ? "action-on" : "action-off");

    if (typeof s.cams_swapped === "boolean" && s.cams_swapped !== camsSwapped) {
      camsSwapped = s.cams_swapped;
      syncCamLabels();
    }

    syncExtraCamPanel(s.cameras);

    pianoMode = Boolean(s.piano_mode);
    const pBtn = document.getElementById("btn-piano-mode");
    const pBar = document.getElementById("piano-bar");
    if (pBtn && pBar) {
      pBtn.textContent = pianoMode ? "PIANO: ON" : "PIANO: OFF";
      pBtn.classList.toggle("active", pianoMode);
      pBar.classList.toggle("hidden", !pianoMode);
    }
    if (s.piano_cal) {
      whiteDepthMm = Math.round(Number(s.piano_cal.white_depth_mm || 36));
      blackDepthMm = Math.round(Number(s.piano_cal.black_depth_mm || 24));
      const wdEl = document.getElementById("wdepth-val");
      if (wdEl) wdEl.textContent = `${whiteDepthMm}`;
      const bdEl = document.getElementById("bdepth-val");
      if (bdEl) bdEl.textContent = `${blackDepthMm}`;
      const calBadge = document.getElementById("piano-cal-badge");
      const calibrated = Boolean(s.piano_cal.calibrated);
      if (calBadge) {
        if (s.piano_playing && s.piano_current_note) {
          const qlen = Number(s.piano_queue_len || 0);
          calBadge.textContent = qlen > 0 ? `PLAY ${s.piano_current_note} (+${qlen})` : `PLAY ${s.piano_current_note}`;
          calBadge.className = "badge badge-moving";
        } else {
          calBadge.textContent = calibrated ? "C4–C5 READY" : "SET C4 & C5";
          calBadge.className = "badge " + (calibrated ? "badge-settled" : "badge-idle");
        }
      }
      document.querySelectorAll(".pkey").forEach((k) => {
        // Keep keys enabled while playing so fast agents (Skydive) can queue notes seamlessly!
        k.disabled = !calibrated;
        k.classList.toggle("active", Boolean(s.piano_playing && s.piano_current_note === k.dataset.note));
      });
      const mBtn = document.getElementById("btn-melody-play");
      if (mBtn) mBtn.disabled = !calibrated;
    }

    const tempBadge = document.getElementById("temp-badge");
    if (tempBadge) {
      const maxT = Number(s.max_temp_c || 0);
      if (maxT > 0) {
        tempBadge.classList.remove("hidden");
        if (maxT >= 70) {
          tempBadge.textContent = `OVERHEAT ${maxT}°C`;
          tempBadge.className = "badge badge-off";
        } else if (maxT >= 62) {
          tempBadge.textContent = `HOT ${maxT}°C`;
          tempBadge.className = "badge badge-moving";
        } else {
          tempBadge.textContent = `${maxT}°C`;
          tempBadge.className = "badge badge-idle";
        }
      } else {
        tempBadge.classList.add("hidden");
      }
    }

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
  }

  // Keyboard bindings (intentionally avoids Esc — reserved by OpenAI Skydive)
  window.addEventListener("keydown", (ev) => {
    if (ev.metaKey || ev.ctrlKey || ev.altKey) {
      stopAllHolds();
      return;
    }
    if (ev.repeat) return;
    // Allow typing inside melody input without triggering robot hotkeys
    const tag = (ev.target && ev.target.tagName) ? ev.target.tagName.toUpperCase() : "";
    if (tag === "INPUT" || tag === "TEXTAREA") return;
    const k = ev.key.toLowerCase();
    if (k === "x") { triggerStop(); return; }
    // Suppress all other motion shortcuts while a modal (Quit / Guide) is open
    const quitOpen = !document.getElementById("quit-modal").classList.contains("hidden");
    const guideOpen = !document.getElementById("guide-modal").classList.contains("hidden");
    if (quitOpen || guideOpen) return;
    if (k === "1") { send({ cmd: "set_step_level", level: "fine" }); return; }
    if (k === "2") { send({ cmd: "set_step_level", level: "med" }); return; }
    if (k === "p") { triggerPark(); return; }
    if (ev.code === "Space" && pianoMode) {
      ev.preventDefault();
      stopAllHolds();
      flashButton("btn-strike-white");
      send({ cmd: "piano_strike", key_type: "white" });
      return;
    }
    if (k === "b" && pianoMode) {
      ev.preventDefault();
      stopAllHolds();
      flashButton("btn-strike-black");
      send({ cmd: "piano_strike", key_type: "black" });
      return;
    }
    if (IK_KEYS[k]) {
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
      if (ev.button !== 0) return;
      ev.preventDefault();
      startHold(k);
    });
    const end = () => stopHold(k);
    btn.addEventListener("pointerup", end);
    btn.addEventListener("pointerleave", end);
    btn.addEventListener("pointercancel", end);
  });

  document.querySelectorAll("[data-step]").forEach((btn) => {
    btn.addEventListener("click", () => send({ cmd: "set_step_level", level: btn.dataset.step }));
  });

  document.querySelectorAll("[data-swap-cams]").forEach((btn) => {
    btn.addEventListener("click", () => {
      camsSwapped = !camsSwapped;
      syncCamLabels();
      send({ cmd: "swap_cam_labels" });
      showToast("SWAPPED CAMERA LABELS", "info", 900);
    });
  });

  const toggleReticle = () => {
    reticleOn = !reticleOn;
    syncCamLabels();
  };
  document.getElementById("btn-reticle-fixed").addEventListener("click", toggleReticle);
  document.getElementById("btn-reticle-handeye").addEventListener("click", toggleReticle);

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
  document.querySelectorAll("[data-extra-cam]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.extraCam;
      send({ cmd: "set_extra_cam", cam: target });
      const labels = { off: "3RD CAMERA OFF", macbook: "SWITCHING TO MACBOOK CAMERA...", iphone: "SWITCHING TO IPHONE CONTINUITY CAMERA..." };
      showToast(labels[target] || "3RD CAMERA UPDATED", "info", 1100);
    });
  });

  document.getElementById("btn-piano-mode").addEventListener("click", () => {
    const next = !pianoMode;
    send({ cmd: "set_piano_mode", enabled: next });
    showToast(next ? "PIANO MODE ON (V2 FINGER OFFSET)" : "PIANO MODE OFF", "info", 1100);
  });
  document.getElementById("btn-strike-white").addEventListener("click", () => {
    stopAllHolds();
    flashButton("btn-strike-white");
    send({ cmd: "piano_strike", key_type: "white" });
  });
  document.getElementById("btn-strike-black").addEventListener("click", () => {
    stopAllHolds();
    flashButton("btn-strike-black");
    send({ cmd: "piano_strike", key_type: "black" });
  });
  document.getElementById("btn-set-c4").addEventListener("click", () => {
    send({ cmd: "piano_calibrate", key: "C4" });
    showToast("SAVED C4 HOVER POSITION", "info", 1100);
  });
  document.getElementById("btn-set-c5").addEventListener("click", () => {
    send({ cmd: "piano_calibrate", key: "C5" });
    showToast("SAVED C5 HOVER POSITION", "info", 1100);
  });
  document.getElementById("btn-wdepth-minus").addEventListener("click", () => {
    send({ cmd: "piano_depth", key_type: "white", depth_mm: Math.max(10, whiteDepthMm - 2) });
  });
  document.getElementById("btn-wdepth-plus").addEventListener("click", () => {
    send({ cmd: "piano_depth", key_type: "white", depth_mm: Math.min(50, whiteDepthMm + 2) });
  });
  document.getElementById("btn-bdepth-minus").addEventListener("click", () => {
    send({ cmd: "piano_depth", key_type: "black", depth_mm: Math.max(8, blackDepthMm - 2) });
  });
  document.getElementById("btn-bdepth-plus").addEventListener("click", () => {
    send({ cmd: "piano_depth", key_type: "black", depth_mm: Math.min(40, blackDepthMm + 2) });
  });
  document.querySelectorAll(".pkey").forEach((btn) => {
    btn.addEventListener("click", () => {
      const note = btn.dataset.note;
      if (note) send({ cmd: "piano_play", notes: [note] });
      btn.blur();
    });
  });
  const melodyForm = document.getElementById("piano-melody-form");
  if (melodyForm) {
    melodyForm.addEventListener("submit", (ev) => {
      ev.preventDefault();
      const inp = document.getElementById("piano-melody-input");
      const raw = (inp ? inp.value : "").trim();
      if (!raw) return;
      const notes = raw.split(/[\s,]+/).filter(Boolean);
      if (notes.length) {
        send({ cmd: "piano_play", notes });
        showToast(`QUEUED ${notes.length} NOTE${notes.length > 1 ? "S" : ""}`, "info", 1000);
      }
      if (inp) inp.blur();
    });
  }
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

  syncCamLabels();
  connectWS();
})();
