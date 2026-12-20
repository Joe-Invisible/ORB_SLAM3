// Remote ORB-SLAM3 viewer page.
//
// Receives status (JSON), frame and preview images (JPEG) and map snapshots
// (binary) from the WebSocket at /stream; the format is documented in
// project/remote_viewer/ViewerMessages.h. Draws the map with WebGL2.
//
// World coordinates are ORB-SLAM3's: x right, y down, z forward of the first
// keyframe. The view therefore treats -y as up, like the Pangolin viewer.

"use strict";

(function () {

  // ---------------------------------------------------------------------
  // Vector and matrix helpers. Matrices are column-major, as WebGL expects.

  const Vec3 = {
    add: (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]],
    sub: (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]],
    scale: (a, s) => [a[0] * s, a[1] * s, a[2] * s],
    dot: (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2],
    cross: (a, b) => [
      a[1] * b[2] - a[2] * b[1],
      a[2] * b[0] - a[0] * b[2],
      a[0] * b[1] - a[1] * b[0],
    ],
    normalize: (a) => {
      const length = Math.hypot(a[0], a[1], a[2]) || 1;
      return [a[0] / length, a[1] / length, a[2] / length];
    },
  };

  const Mat4 = {
    perspective(fieldOfViewY, aspect, near, far) {
      const f = 1 / Math.tan(fieldOfViewY / 2);
      const out = new Float32Array(16);
      out[0] = f / aspect;
      out[5] = f;
      out[10] = (far + near) / (near - far);
      out[11] = -1;
      out[14] = (2 * far * near) / (near - far);
      return out;
    },

    lookAt(eye, target, up) {
      const back = Vec3.normalize(Vec3.sub(eye, target));
      const right = Vec3.normalize(Vec3.cross(up, back));
      const trueUp = Vec3.cross(back, right);
      return new Float32Array([
        right[0], trueUp[0], back[0], 0,
        right[1], trueUp[1], back[1], 0,
        right[2], trueUp[2], back[2], 0,
        -Vec3.dot(right, eye), -Vec3.dot(trueUp, eye), -Vec3.dot(back, eye), 1,
      ]);
    },

    multiply(a, b) {
      const out = new Float32Array(16);
      for (let column = 0; column < 4; column++) {
        for (let row = 0; row < 4; row++) {
          let sum = 0;
          for (let k = 0; k < 4; k++) {
            sum += a[k * 4 + row] * b[column * 4 + k];
          }
          out[column * 4 + row] = sum;
        }
      }
      return out;
    },
  };

  const clamp = (value, low, high) => Math.min(high, Math.max(low, value));

  // ---------------------------------------------------------------------
  // Orbit camera around a target point.

  const WORLD_UP = [0, -1, 0];
  const WORLD_FORWARD = [0, 0, 1];
  const WORLD_RIGHT = [1, 0, 0];
  const FIELD_OF_VIEW = 0.9;  // radians, vertical

  class OrbitCamera {
    constructor() {
      this.reset();
    }

    // Same starting view as the Pangolin viewer: behind and above the origin.
    reset() {
      this.target = [0, 0, 0];
      this.distance = 1.9;
      this.yaw = 0;
      this.pitch = 0.37;
    }

    eye() {
      const horizontal = Vec3.add(
        Vec3.scale(WORLD_FORWARD, -Math.cos(this.yaw)),
        Vec3.scale(WORLD_RIGHT, Math.sin(this.yaw)));
      const direction = Vec3.add(
        Vec3.scale(horizontal, Math.cos(this.pitch)),
        Vec3.scale(WORLD_UP, Math.sin(this.pitch)));
      return Vec3.add(this.target, Vec3.scale(direction, this.distance));
    }

    viewMatrix() {
      return Mat4.lookAt(this.eye(), this.target, WORLD_UP);
    }

    // Drag distances in CSS pixels. The scene follows the finger.
    rotate(dx, dy) {
      this.yaw -= dx * 0.008;
      this.pitch = clamp(this.pitch + dy * 0.008, -1.5, 1.5);
    }

    zoom(factor) {
      this.distance = clamp(this.distance * factor, 0.05, 500);
    }

    pan(dx, dy, viewportHeight) {
      const forward = Vec3.normalize(Vec3.sub(this.target, this.eye()));
      const right = Vec3.normalize(Vec3.cross(forward, WORLD_UP));
      const up = Vec3.cross(right, forward);
      const worldPerPixel = (2 * this.distance * Math.tan(FIELD_OF_VIEW / 2)) / viewportHeight;
      this.target = Vec3.add(this.target, Vec3.scale(right, -dx * worldPerPixel));
      this.target = Vec3.add(this.target, Vec3.scale(up, dy * worldPerPixel));
    }
  }

  // ---------------------------------------------------------------------
  // WebGL drawing.

  const VERTEX_SHADER = `#version 300 es
    in vec3 aPosition;
    in vec3 aColor;
    uniform mat4 uViewProjection;
    uniform float uPointSize;
    out vec3 vColor;
    void main() {
      gl_Position = uViewProjection * vec4(aPosition, 1.0);
      gl_PointSize = uPointSize;
      vColor = aColor;
    }`;

  const FRAGMENT_SHADER = `#version 300 es
    precision mediump float;
    in vec3 vColor;
    uniform bool uRoundPoints;
    out vec4 outColor;
    void main() {
      if (uRoundPoints) {
        vec2 offset = gl_PointCoord - 0.5;
        if (dot(offset, offset) > 0.25) {
          discard;
        }
      }
      outColor = vec4(vColor, 1.0);
    }`;

  function compileShader(gl, type, source) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      throw new Error(gl.getShaderInfoLog(shader));
    }
    return shader;
  }

  function createProgram(gl) {
    const program = gl.createProgram();
    gl.attachShader(program, compileShader(gl, gl.VERTEX_SHADER, VERTEX_SHADER));
    gl.attachShader(program, compileShader(gl, gl.FRAGMENT_SHADER, FRAGMENT_SHADER));
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      throw new Error(gl.getProgramInfoLog(program));
    }
    return {
      handle: program,
      position: gl.getAttribLocation(program, "aPosition"),
      color: gl.getAttribLocation(program, "aColor"),
      viewProjection: gl.getUniformLocation(program, "uViewProjection"),
      pointSize: gl.getUniformLocation(program, "uPointSize"),
      roundPoints: gl.getUniformLocation(program, "uRoundPoints"),
    };
  }

  // A set of points or line segments: float positions and byte RGB colours.
  class Drawable {
    constructor(gl, program, mode) {
      this.gl = gl;
      this.mode = mode;
      this.count = 0;
      this.vertexArray = gl.createVertexArray();
      this.positionBuffer = gl.createBuffer();
      this.colorBuffer = gl.createBuffer();

      gl.bindVertexArray(this.vertexArray);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.positionBuffer);
      gl.enableVertexAttribArray(program.position);
      gl.vertexAttribPointer(program.position, 3, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.colorBuffer);
      gl.enableVertexAttribArray(program.color);
      gl.vertexAttribPointer(program.color, 3, gl.UNSIGNED_BYTE, true, 0, 0);
      gl.bindVertexArray(null);
    }

    update(positions, colors) {
      const gl = this.gl;
      gl.bindBuffer(gl.ARRAY_BUFFER, this.positionBuffer);
      gl.bufferData(gl.ARRAY_BUFFER, positions, gl.DYNAMIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.colorBuffer);
      gl.bufferData(gl.ARRAY_BUFFER, colors, gl.DYNAMIC_DRAW);
      this.count = positions.length / 3;
    }

    draw() {
      if (this.count === 0) {
        return;
      }
      this.gl.bindVertexArray(this.vertexArray);
      this.gl.drawArrays(this.mode, 0, this.count);
    }
  }

  // Collects line segments before uploading them to a Drawable.
  class LineBuilder {
    constructor() {
      this.positions = [];
      this.colors = [];
    }

    add(from, to, color) {
      this.positions.push(from[0], from[1], from[2], to[0], to[1], to[2]);
      this.colors.push(color[0], color[1], color[2], color[0], color[1], color[2]);
    }

    upload(drawable) {
      drawable.update(new Float32Array(this.positions), new Uint8Array(this.colors));
    }
  }

  // Applies a row-major 3x4 camera-to-world pose to a camera-frame point.
  function transform(pose, offset, point) {
    const result = [0, 0, 0];
    for (let row = 0; row < 3; row++) {
      const base = offset + row * 4;
      result[row] = pose[base] * point[0] + pose[base + 1] * point[1] +
                    pose[base + 2] * point[2] + pose[base + 3];
    }
    return result;
  }

  // Camera pyramid with the proportions MapDrawer uses.
  function addFrustum(lines, pose, offset, size, color) {
    const w = size;
    const h = w * 0.75;
    const z = w * 0.6;
    const origin = transform(pose, offset, [0, 0, 0]);
    const corners = [[w, h, z], [w, -h, z], [-w, -h, z], [-w, h, z]]
      .map((corner) => transform(pose, offset, corner));
    for (let i = 0; i < 4; i++) {
      lines.add(origin, corners[i], color);
      lines.add(corners[i], corners[(i + 1) % 4], color);
    }
  }

  const KEYFRAME_COLOR = [0, 0, 255];
  const GRAPH_COLOR = [0, 170, 0];
  const CAMERA_COLOR = [0, 200, 0];
  const KEYFRAME_SIZE = 0.05;
  const CAMERA_SIZE = 0.08;

  // ---------------------------------------------------------------------
  // Page state.

  const canvas = document.getElementById("map-canvas");
  const gl = canvas.getContext("webgl2", { antialias: true });
  if (!gl) {
    document.getElementById("scene-hint").textContent =
      "This browser does not support WebGL2, so the map cannot be shown.";
    return;
  }
  const program = createProgram(gl);
  const pointCloud = new Drawable(gl, program, gl.POINTS);
  const keyframeLines = new Drawable(gl, program, gl.LINES);
  const graphLines = new Drawable(gl, program, gl.LINES);
  const cameraLines = new Drawable(gl, program, gl.LINES);

  const camera = new OrbitCamera();
  const view = {
    follow: true,
    showPoints: true,
    showKeyframes: true,
    showGraph: true,
  };
  let currentCameraPosition = [0, 0, 0];
  let renderQueued = false;

  function requestRender() {
    if (!renderQueued) {
      renderQueued = true;
      requestAnimationFrame(render);
    }
  }

  function render() {
    renderQueued = false;

    const pixelRatio = window.devicePixelRatio || 1;
    const width = Math.round(canvas.clientWidth * pixelRatio);
    const height = Math.round(canvas.clientHeight * pixelRatio);
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    if (width === 0 || height === 0) {
      return;
    }

    if (view.follow) {
      camera.target = currentCameraPosition;
    }

    gl.viewport(0, 0, width, height);
    gl.clearColor(1, 1, 1, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);

    const projection = Mat4.perspective(FIELD_OF_VIEW, width / height, 0.01, 1000);
    gl.useProgram(program.handle);
    gl.uniformMatrix4fv(program.viewProjection, false,
                        Mat4.multiply(projection, camera.viewMatrix()));

    if (view.showPoints) {
      gl.uniform1f(program.pointSize, 2 * pixelRatio);
      gl.uniform1i(program.roundPoints, 1);
      pointCloud.draw();
    }
    gl.uniform1i(program.roundPoints, 0);
    if (view.showGraph) {
      graphLines.draw();
    }
    if (view.showKeyframes) {
      keyframeLines.draw();
    }
    cameraLines.draw();
  }

  window.addEventListener("resize", requestRender);

  // ---------------------------------------------------------------------
  // Messages from the SLAM process.

  const frameImage = document.getElementById("frame");
  const previewImage = document.getElementById("preview");
  const previewFigure = document.getElementById("preview-figure");
  const connectionBadge = document.getElementById("connection");
  const waitingOverlay = document.getElementById("waiting");
  const stateBadge = document.getElementById("tracking-state");
  const countsText = document.getElementById("counts");
  const rateText = document.getElementById("rate");

  let framesThisSecond = 0;
  setInterval(() => {
    rateText.textContent = framesThisSecond > 0 ? `${framesThisSecond} images/s` : "";
    framesThisSecond = 0;
  }, 1000);

  function showJpeg(image, buffer) {
    const blob = new Blob([new Uint8Array(buffer, 4)], { type: "image/jpeg" });
    const previousUrl = image.dataset.url;
    image.dataset.url = URL.createObjectURL(blob);
    image.src = image.dataset.url;
    if (previousUrl) {
      URL.revokeObjectURL(previousUrl);
    }
  }

  function handleStatus(status) {
    stateBadge.textContent = status.stateName;
    stateBadge.classList.toggle("lost", status.state === 3 || status.state === 4);
    countsText.textContent =
      `${status.keyframes} keyframes · ${status.mapPoints} points · frame ${status.frames}`;

    const pose = status.cameraPose;
    currentCameraPosition = [pose[3], pose[7], pose[11]];
    const lines = new LineBuilder();
    addFrustum(lines, pose, 0, CAMERA_SIZE, CAMERA_COLOR);
    lines.upload(cameraLines);
    requestRender();
  }

  function handleMap(buffer) {
    const header = new DataView(buffer);
    const pointCount = header.getUint32(4, true);
    const keyframeCount = header.getUint32(8, true);
    const edgeCount = header.getUint32(12, true);

    let offset = 20;
    const positions = new Float32Array(buffer, offset, pointCount * 3);
    offset += pointCount * 3 * 4;
    const poses = new Float32Array(buffer, offset, keyframeCount * 12);
    offset += keyframeCount * 12 * 4;
    const edges = new Uint32Array(buffer, offset, edgeCount * 2);
    offset += edgeCount * 2 * 4;
    const colors = new Uint8Array(buffer, offset, pointCount * 3);

    pointCloud.update(positions, colors);

    const keyframes = new LineBuilder();
    for (let k = 0; k < keyframeCount; k++) {
      addFrustum(keyframes, poses, k * 12, KEYFRAME_SIZE, KEYFRAME_COLOR);
    }
    keyframes.upload(keyframeLines);

    const graph = new LineBuilder();
    const centre = (k) => [poses[k * 12 + 3], poses[k * 12 + 7], poses[k * 12 + 11]];
    for (let e = 0; e < edgeCount; e++) {
      graph.add(centre(edges[e * 2]), centre(edges[e * 2 + 1]), GRAPH_COLOR);
    }
    graph.upload(graphLines);

    requestRender();
  }

  function handleBinary(buffer) {
    const tag = String.fromCharCode(...new Uint8Array(buffer, 0, 4));
    if (tag === "FRAM") {
      showJpeg(frameImage, buffer);
      framesThisSecond++;
    } else if (tag === "PREV") {
      previewFigure.hidden = false;
      showJpeg(previewImage, buffer);
    } else if (tag === "MAPD") {
      handleMap(buffer);
    }
  }

  function setConnected(connected) {
    connectionBadge.textContent = connected ? "Connected" : "Waiting";
    connectionBadge.classList.toggle("connected", connected);
    connectionBadge.classList.toggle("disconnected", !connected);

    // Cover the last view of a finished run so it does not look live.
    waitingOverlay.hidden = connected;
  }

  function connect() {
    const socket = new WebSocket(`ws://${location.host}/stream`);
    socket.binaryType = "arraybuffer";
    socket.onopen = () => setConnected(true);
    socket.onclose = () => {
      setConnected(false);
      setTimeout(connect, 1000);
    };
    socket.onmessage = (event) => {
      if (typeof event.data === "string") {
        handleStatus(JSON.parse(event.data));
      } else {
        handleBinary(event.data);
      }
    };
  }

  // ---------------------------------------------------------------------
  // Touch and mouse input on the map.

  const pointers = new Map();  // pointerId -> { x, y, button }
  let pinch = null;            // { distance, x, y } of the two-finger gesture

  function pinchState() {
    const [a, b] = Array.from(pointers.values());
    return {
      distance: Math.hypot(a.x - b.x, a.y - b.y),
      x: (a.x + b.x) / 2,
      y: (a.y + b.y) / 2,
    };
  }

  function setFollow(follow) {
    view.follow = follow;
    document.getElementById("follow").classList.toggle("active", follow);
  }

  canvas.addEventListener("pointerdown", (event) => {
    canvas.setPointerCapture(event.pointerId);
    pointers.set(event.pointerId, { x: event.clientX, y: event.clientY, button: event.button });
    pinch = pointers.size === 2 ? pinchState() : null;
  });

  canvas.addEventListener("pointermove", (event) => {
    const pointer = pointers.get(event.pointerId);
    if (!pointer) {
      return;
    }
    const dx = event.clientX - pointer.x;
    const dy = event.clientY - pointer.y;
    pointer.x = event.clientX;
    pointer.y = event.clientY;

    if (pointers.size === 1) {
      const panning = event.pointerType === "mouse" && (pointer.button === 2 || event.shiftKey);
      if (panning) {
        setFollow(false);
        camera.pan(dx, dy, canvas.clientHeight);
      } else {
        camera.rotate(dx, dy);
      }
    } else if (pointers.size === 2 && pinch) {
      const next = pinchState();
      if (next.distance > 0) {
        camera.zoom(pinch.distance / next.distance);
      }
      const moved = Math.hypot(next.x - pinch.x, next.y - pinch.y);
      if (moved > 0.5) {
        setFollow(false);
        camera.pan(next.x - pinch.x, next.y - pinch.y, canvas.clientHeight);
      }
      pinch = next;
    }
    requestRender();
  });

  function releasePointer(event) {
    pointers.delete(event.pointerId);
    pinch = pointers.size === 2 ? pinchState() : null;
  }
  canvas.addEventListener("pointerup", releasePointer);
  canvas.addEventListener("pointercancel", releasePointer);

  canvas.addEventListener("wheel", (event) => {
    event.preventDefault();
    camera.zoom(Math.exp(event.deltaY * 0.001));
    requestRender();
  }, { passive: false });

  canvas.addEventListener("contextmenu", (event) => event.preventDefault());
  // Stop Safari from zooming the whole page on a pinch.
  document.addEventListener("gesturestart", (event) => event.preventDefault());

  // ---------------------------------------------------------------------
  // Buttons.

  function bindToggle(id, key) {
    const button = document.getElementById(id);
    button.addEventListener("click", () => {
      view[key] = !view[key];
      button.classList.toggle("active", view[key]);
      requestRender();
    });
  }

  document.getElementById("follow").addEventListener("click", () => {
    setFollow(!view.follow);
    requestRender();
  });
  document.getElementById("reset-view").addEventListener("click", () => {
    camera.reset();
    requestRender();
  });
  bindToggle("show-points", "showPoints");
  bindToggle("show-keyframes", "showKeyframes");
  bindToggle("show-graph", "showGraph");

  connect();
  requestRender();
})();
