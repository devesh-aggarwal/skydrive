(() => {
  let ws = null;
  let mode = "ik";
  let torque = true;
  let xyYaw = 0;
  const heldIntervals = new Map();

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

  function send(payload) {
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify(payload));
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

  function fireKey(key) {
    const map = mode === "ik" ? IK_KEYS : JOINT_KEYS;
    const payload = map[key];
    if (!payload) return false;
    flashKey(key);
    send(payload);
    return true;
  }

  function startHold(key) {
    if (heldIntervals.has(key)) return;
    if (!fireKey(key)) return;
    const id = setInterval(() => fireKey(key), 100);
    heldIntervals.set(key, id);
  }

  function stopHold(key) {
    const id = heldIntervals.get(key);
    if (id !== undefined) {
      clearInterval(id);
      heldIntervals.delete(key);
    }
  }

  function stopAllHolds() {
    for (const id of heldIntervals.values()) clearInterval(id);
    heldIntervals.clear();
  }

  function connectWS() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    ws = new WebSocket(`${proto}://${location.host}/ws`);
    ws.onmessage = (ev) => {
      try {
        renderState(JSON.parse(ev.data));
      } catch (_) {}
    };
    ws.onclose = () => {
      const badge = document.getElementById("conn-badge");
      badge.textContent = "OFFLINE";
      badge.className = "badge badge-off";
      setTimeout(connectWS, 1000);
    };
  }

  function renderState(s) {
    mode = s.mode || "ik";
    torque = Boolean(s.torque);
    xyYaw = Number(s.xy_yaw_deg || 0);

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

    const statusEl = document.getElementById("status-msg");
    statusEl.textContent = s.status || "";
    statusEl.className =
      "status-text" + (/LIMIT|ERR|OFF|STOP/.test(s.status || "") ? " warn" : "");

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

    document.getElementById("btn-xy-yaw").textContent = `XY ${Math.round(xyYaw)}°`;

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
    const k = ev.key.toLowerCase();
    if (k === "1") { send({ cmd: "set_step_level", level: "fine" }); return; }
    if (k === "2") { send({ cmd: "set_step_level", level: "med" }); return; }
    if (k === "3") { send({ cmd: "set_step_level", level: "coarse" }); return; }
    if (k === "m") { send({ cmd: "set_mode", mode: mode === "ik" ? "joint" : "ik" }); return; }
    if (k === "h") { send({ cmd: "home" }); return; }
    if (k === "x") { stopAllHolds(); send({ cmd: "stop" }); return; }
    if (ev.repeat) return;
    if (IK_KEYS[k] || JOINT_KEYS[k]) {
      ev.preventDefault();
      startHold(k);
    }
  });

  window.addEventListener("keyup", (ev) => stopHold(ev.key.toLowerCase()));
  window.addEventListener("blur", stopAllHolds);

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
    btn.addEventListener("click", () => send({ cmd: "set_mode", mode: btn.dataset.mode }));
  });

  document.querySelectorAll("[data-step]").forEach((btn) => {
    btn.addEventListener("click", () => send({ cmd: "set_step_level", level: btn.dataset.step }));
  });

  document.getElementById("btn-home").addEventListener("click", () => send({ cmd: "home" }));
  document.getElementById("btn-stop").addEventListener("click", () => {
    stopAllHolds();
    send({ cmd: "stop" });
  });
  document.getElementById("btn-torque").addEventListener("click", () => {
    send({ cmd: "set_torque", enabled: !torque });
  });
  document.getElementById("btn-xy-yaw").addEventListener("click", () => {
    send({ cmd: "set_xy_yaw", yaw_deg: (xyYaw + 90) % 360 });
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
