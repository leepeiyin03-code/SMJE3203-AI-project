const STYLE_URL = new URL('./machine.css', import.meta.url).href;

const blocks = [
  ['foundation', 0, 0, 0, 234, 166, 23, 'dark'],
  ['foot foot-a', -88, -60, -8, 28, 26, 8, 'dark'],
  ['foot foot-b', 88, -60, -8, 28, 26, 8, 'dark'],
  ['foot foot-c', -88, 60, -8, 28, 26, 8, 'dark'],
  ['foot foot-d', 88, 60, -8, 28, 26, 8, 'dark'],
  ['bed-slide', 0, 16, 23, 178, 112, 9, 'metal'],
  ['bed', 0, 16, 32, 166, 98, 9, 'bed'],
  ['column column-l', -97, -37, 23, 29, 46, 126, 'metal'],
  ['column column-r', 97, -37, 23, 29, 46, 126, 'metal'],
  ['column-inset inset-l', -97, -11, 34, 13, 5, 102, 'dark'],
  ['column-inset inset-r', 97, -11, 34, 13, 5, 102, 'dark'],
  ['bridge', 0, -37, 145, 225, 36, 30, 'metal'],
  ['bridge-rail', 0, -16, 150, 185, 5, 9, 'rail'],
  ['bridge-cap', 0, -37, 175, 213, 30, 6, 'dark'],
  ['fixture', 0, 12, 41, 89, 60, 7, 'dark'],
  ['jaw jaw-a', -43, 12, 48, 11, 68, 12, 'metal'],
  ['jaw jaw-b', 43, 12, 48, 11, 68, 12, 'metal'],
  ['wax', 0, 12, 48, 67, 47, 14, 'wax'],
  ['control', 132, 32, 26, 28, 36, 47, 'dark'],
  ['control-screen', 132, 52, 45, 19, 2, 17, 'screen'],
];

const movingBlocks = [
  ['carriage', 0, -10, 127, 45, 27, 38, 'dark'],
  ['carriage-arm', 0, 4, 119, 36, 40, 20, 'metal'],
  ['spindle', 0, 15, 83, 26, 27, 49, 'spindle'],
  ['spindle-ring', 0, 15, 78, 29, 29, 8, 'rail'],
  ['collet', 0, 15, 70, 15, 16, 10, 'dark'],
  ['cutter', 0, 15, 58, 6, 6, 15, 'tool'],
];

function cube([name, x, y, z, width, depth, height, material]) {
  return `<div class="block ${name} ${material}" style="--x:${x}px;--y:${y}px;--z:${z}px;--w:${width}px;--d:${depth}px;--h:${height}px" aria-hidden="true">` +
    ['top', 'bottom', 'front', 'back', 'left', 'right'].map(face => `<i class="face ${face}"></i>`).join('') +
    '</div>';
}

class CNCMachine extends HTMLElement {
  constructor() {
    super();
    this.attachShadow({mode: 'open'});
    this._rotation = {x: 61, z: -35};
    this._running = false;
    this._condition = 'unknown';
    this._stage = '';
    this._drag = null;
    this._scale = 1;
    this.shadowRoot.innerHTML = `
      <link rel="stylesheet" href="${STYLE_URL}">
      <div class="machine-stage">
        <div class="vignette" aria-hidden="true"></div>
        <div class="scene-heading"><span class="scene-title">CNC MILL / 3-AXIS</span><span class="scene-subtitle">Illustrative machine view</span></div>
        <div class="viewport" tabindex="0" role="img" aria-label="Interactive illustrative 3D CNC milling machine. Drag to rotate, or use the arrow keys. Home resets the view.">
          <div class="world">
            <div class="floor" aria-hidden="true"></div>
            <div class="machine-shadow" aria-hidden="true"></div>
            ${blocks.map(cube).join('')}
            <div class="bed-grooves" aria-hidden="true"></div>
            <div class="cut-path" aria-hidden="true"></div>
            <div class="moving-assembly">${movingBlocks.map(cube).join('')}<div class="tool-glow" aria-hidden="true"></div></div>
          </div>
        </div>
        <div class="scene-footer"><span class="orbit-hint"><svg viewBox="0 0 20 20" aria-hidden="true"><path d="M6 7a6 6 0 0 1 9 1M14 13a6 6 0 0 1-9-1M15 4v4h-4M5 16v-4h4"/></svg><span>Drag to orbit</span></span><span class="orientation" aria-hidden="true"><i class="axis x">X</i><i class="axis y">Y</i><i class="axis z">Z</i></span></div>
      </div>`;
    this._world = this.shadowRoot.querySelector('.world');
    this._viewport = this.shadowRoot.querySelector('.viewport');
    this._moving = this.shadowRoot.querySelector('.moving-assembly');
    this._onPointerDown = this._onPointerDown.bind(this);
    this._onPointerMove = this._onPointerMove.bind(this);
    this._onPointerUp = this._onPointerUp.bind(this);
    this._onKeyDown = this._onKeyDown.bind(this);
    this._resizeObserver = new ResizeObserver(entries => {
      const {width, height} = entries[0].contentRect;
      this._scale = Math.min(width / 390, height / 325, 1.55);
      this._renderRotation();
    });
  }

  connectedCallback() {
    this._viewport.addEventListener('pointerdown', this._onPointerDown);
    this._viewport.addEventListener('pointermove', this._onPointerMove);
    this._viewport.addEventListener('pointerup', this._onPointerUp);
    this._viewport.addEventListener('pointercancel', this._onPointerUp);
    this._viewport.addEventListener('keydown', this._onKeyDown);
    this._resizeObserver.observe(this.shadowRoot.querySelector('.machine-stage'));
    this._renderRotation();
    this.setCondition(this._condition);
    this.setRunning(this._running);
  }

  disconnectedCallback() {
    this._resizeObserver.disconnect();
    this._viewport.removeEventListener('pointerdown', this._onPointerDown);
    this._viewport.removeEventListener('pointermove', this._onPointerMove);
    this._viewport.removeEventListener('pointerup', this._onPointerUp);
    this._viewport.removeEventListener('pointercancel', this._onPointerUp);
    this._viewport.removeEventListener('keydown', this._onKeyDown);
  }

  setView(view = 'iso') {
    const views = {iso: {x: 61, z: -35}, front: {x: 84, z: 0}, top: {x: 18, z: -18}};
    this._rotation = {...(views[view] || views.iso)};
    this._renderRotation();
    return this;
  }

  setRunning(running) {
    this._running = Boolean(running);
    this.toggleAttribute('running', this._running);
    return this;
  }

  setCondition(condition = 'unknown') {
    this._condition = ['worn', 'unworn', 'unknown'].includes(condition) ? condition : 'unknown';
    this.setAttribute('condition', this._condition);
    return this;
  }

  setStage(stage = '') {
    this._stage = String(stage);
    this._viewport.setAttribute('aria-label', `Interactive illustrative 3D CNC milling machine${this._stage ? ', ' + this._stage : ''}. Drag to rotate, or use the arrow keys. Home resets the view.`);
    return this;
  }

  /** Map recorded positions into a bounded illustrative scene, not physical kinematics. */
  setTelemetry(reading, bounds) {
    const position = reading?.position;
    if (!position || !['x', 'y', 'z'].every(axis => Number.isFinite(position[axis]))) return this;
    const mapped = (axis, low, high) => {
      const range = bounds?.[axis];
      if (!Array.isArray(range) || !range.every(Number.isFinite) || range[1] <= range[0]) return (low + high) / 2;
      const fraction = Math.max(0, Math.min(1, (position[axis] - range[0]) / (range[1] - range[0])));
      return low + fraction * (high - low);
    };
    this.setRunning(false);
    this._moving.style.transform = `translate3d(${mapped('x', -24, 24)}px,${mapped('y', -10, 10)}px,${mapped('z', 0, 10)}px)`;
    this.setStage(reading.stage || '');
    this.setAttribute('data-driven', '');
    this.shadowRoot.querySelector('.scene-subtitle').textContent = 'Illustrative axis mapping · recorded positions';
    return this;
  }

  _renderRotation() {
    this._world.style.transform = `scale(${this._scale}) rotateX(${this._rotation.x}deg) rotateZ(${this._rotation.z}deg)`;
  }

  _onPointerDown(event) {
    if (event.button !== 0) return;
    this._drag = {x: event.clientX, y: event.clientY, rotationX: this._rotation.x, rotationZ: this._rotation.z};
    this._viewport.setPointerCapture(event.pointerId);
    this._viewport.classList.add('dragging');
  }

  _onPointerMove(event) {
    if (!this._drag) return;
    this._rotation.z = this._drag.rotationZ + (event.clientX - this._drag.x) * .45;
    this._rotation.x = Math.max(15, Math.min(87, this._drag.rotationX - (event.clientY - this._drag.y) * .35));
    this._renderRotation();
  }

  _onPointerUp(event) {
    this._drag = null;
    this._viewport.classList.remove('dragging');
    if (this._viewport.hasPointerCapture(event.pointerId)) this._viewport.releasePointerCapture(event.pointerId);
  }

  _onKeyDown(event) {
    const steps = {ArrowLeft: [0, -7], ArrowRight: [0, 7], ArrowUp: [-5, 0], ArrowDown: [5, 0]};
    if (event.key === 'Home') {
      event.preventDefault();
      this.setView('iso');
    } else if (steps[event.key]) {
      event.preventDefault();
      this._rotation.x = Math.max(15, Math.min(87, this._rotation.x + steps[event.key][0]));
      this._rotation.z += steps[event.key][1];
      this._renderRotation();
    }
  }
}

if (!customElements.get('cnc-machine')) customElements.define('cnc-machine', CNCMachine);
export {CNCMachine};
