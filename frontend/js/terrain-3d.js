const ROWS = 70;
const COLS = 35;

const SHADERS = {
    vertex: `
        attribute vec3 position;
        attribute vec3 a_color;
        attribute vec3 a_normal;
        attribute float a_selected;
        uniform mat4 u_projection;
        uniform mat4 u_view;
        uniform mat4 u_model;
        varying vec3 v_color;
        varying vec3 v_normal;
        varying vec3 v_position;
        varying float v_selected;
        void main() {
            vec4 world = u_model * vec4(position, 1.0);
            v_position = world.xyz;
            v_color = a_color;
            v_normal = normalize(mat3(u_model) * a_normal);
            v_selected = a_selected;
            gl_Position = u_projection * u_view * world;
        }
    `,
    fragment: `
        precision highp float;
        uniform vec3 u_light;
        uniform vec3 u_selectedColor;
        varying vec3 v_color;
        varying vec3 v_normal;
        varying vec3 v_position;
        varying float v_selected;
        void main() {
            float diffuse = max(dot(normalize(v_normal), normalize(u_light)), 0.0);
            float light = 0.52 + diffuse * 0.56;
            vec3 color = mix(v_color * light, vec3(1.0, 0.78, 0.25), v_selected);
            gl_FragColor = vec4(color, 1.0);
        }
    `,
};

const CONFIG = {
    T: { min: -4, max: 24, value: (cell) => cell.T - 273.15, palette: [[15, 43, 82], [32, 112, 158], [59, 184, 190], [240, 210, 113], [224, 119, 70]] },
    RH: { min: 0, max: 100, value: (cell) => cell.RH, palette: [[239, 225, 193], [151, 211, 203], [64, 158, 183], [38, 91, 145]] },
    WIND: { min: 0, max: 12, value: (cell) => Math.hypot(cell.U, cell.V), palette: [[224, 236, 226], [100, 197, 183], [54, 129, 173], [110, 91, 170]] },
};

function mixColor(palette, value) {
    const amount = Math.min(0.9999, Math.max(0, value));
    const position = amount * (palette.length - 1);
    const index = Math.floor(position);
    const factor = position - index;
    const a = palette[index];
    const b = palette[index + 1] ?? a;
    return a.map((channel, i) => (channel + (b[i] - channel) * factor) / 255);
}

function normalize(vector) {
    const length = Math.hypot(...vector) || 1;
    return vector.map((value) => value / length);
}

function multiply4(a, b) {
    const out = new Float32Array(16);
    for (let col = 0; col < 4; col += 1) {
        for (let row = 0; row < 4; row += 1) {
            out[col * 4 + row] = a[row] * b[col * 4] + a[4 + row] * b[col * 4 + 1] + a[8 + row] * b[col * 4 + 2] + a[12 + row] * b[col * 4 + 3];
        }
    }
    return out;
}

function transformPoint(matrix, x, y, z) {
    const w = matrix[3] * x + matrix[7] * y + matrix[11] * z + matrix[15];
    return [
        (matrix[0] * x + matrix[4] * y + matrix[8] * z + matrix[12]) / w,
        (matrix[1] * x + matrix[5] * y + matrix[9] * z + matrix[13]) / w,
        (matrix[2] * x + matrix[6] * y + matrix[10] * z + matrix[14]) / w,
    ];
}

function perspective(fov, aspect, near, far) {
    const f = 1 / Math.tan(fov / 2);
    const range = 1 / (near - far);
    return new Float32Array([f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (near + far) * range, -1, 0, 0, 2 * near * far * range, 0]);
}

function lookAt(eye, center, up) {
    const z = normalize(eye.map((value, index) => value - center[index]));
    const x = normalize([up[1] * z[2] - up[2] * z[1], up[2] * z[0] - up[0] * z[2], up[0] * z[1] - up[1] * z[0]]);
    const y = [z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]];
    return new Float32Array([
        x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0,
        -(x[0] * eye[0] + x[1] * eye[1] + x[2] * eye[2]),
        -(y[0] * eye[0] + y[1] * eye[1] + y[2] * eye[2]),
        -(z[0] * eye[0] + z[1] * eye[1] + z[2] * eye[2]), 1,
    ]);
}

function calculateNormals(positions, indices) {
    const normals = new Float32Array(positions.length);
    for (let i = 0; i < indices.length; i += 3) {
        const ai = indices[i] * 3;
        const bi = indices[i + 1] * 3;
        const ci = indices[i + 2] * 3;
        const a = [positions[ai], positions[ai + 1], positions[ai + 2]];
        const b = [positions[bi], positions[bi + 1], positions[bi + 2]];
        const c = [positions[ci], positions[ci + 1], positions[ci + 2]];
        const ab = b.map((value, j) => value - a[j]);
        const ac = c.map((value, j) => value - a[j]);
        const n = [ab[1] * ac[2] - ab[2] * ac[1], ab[2] * ac[0] - ab[0] * ac[2], ab[0] * ac[1] - ab[1] * ac[0]];
        for (const index of [ai, bi, ci]) {
            normals[index] += n[0];
            normals[index + 1] += n[1];
            normals[index + 2] += n[2];
        }
    }
    for (let i = 0; i < normals.length; i += 3) {
        const n = normalize([normals[i], normals[i + 1], normals[i + 2]]);
        normals.set(n, i);
    }
    return normals;
}

export class CordilleraTerrain3D {
    constructor(canvas, metadata, theme, onCellSelect) {
        this.canvas = canvas;
        this.hasTerrain = Boolean(
            metadata?.latitudes?.length === ROWS
            && metadata?.longitudes?.length === COLS
            && metadata?.elevation_m?.length === ROWS
            && metadata.elevation_m.every((row) => row?.length === COLS && row.every(Number.isFinite))
        );
        this.metadata = this.hasTerrain ? metadata : null;
        this.theme = theme;
        this.onCellSelect = onCellSelect;
        this.gridData = Array.from({ length: ROWS }, () => Array(COLS).fill(null));
        this.variable = 'T';
        this.selected = { row: 32, col: 16 };
        this.rotation = { x: -0.62, y: -0.35 };
        this.zoom = 1;
        this.drag = null;
        this.reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
        this.gl = canvas.getContext('webgl', { antialias: true, alpha: false, preserveDrawingBuffer: true });
        if (!this.gl) throw new Error('WebGL no está disponible en este navegador');
        this.program = this._createProgram();
        this._createMesh();
        this._bindEvents();
        this.resizeObserver = new ResizeObserver(() => this.resize());
        this.resizeObserver.observe(canvas.parentElement);
        this.resize();
        this._animate();
    }

    _createProgram() {
        const gl = this.gl;
        const compile = (type, source) => {
            const shader = gl.createShader(type);
            gl.shaderSource(shader, source);
            gl.compileShader(shader);
            if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
            return shader;
        };
        const program = gl.createProgram();
        gl.attachShader(program, compile(gl.VERTEX_SHADER, SHADERS.vertex));
        gl.attachShader(program, compile(gl.FRAGMENT_SHADER, SHADERS.fragment));
        gl.linkProgram(program);
        if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
        return program;
    }

    _createMesh() {
        this.positions = new Float32Array(ROWS * COLS * 3);
        let minimum = Infinity;
        let maximum = -Infinity;
        if (this.hasTerrain) {
            for (const rowValues of this.metadata.elevation_m) {
                for (const value of rowValues) {
                    minimum = Math.min(minimum, value);
                    maximum = Math.max(maximum, value);
                }
            }
        }
        this.minElevation = this.hasTerrain ? minimum : 0;
        this.maxElevation = this.hasTerrain ? maximum : 1;
        for (let row = 0; row < ROWS; row += 1) {
            for (let col = 0; col < COLS; col += 1) {
                const index = (row * COLS + col) * 3;
                const x = this.hasTerrain
                    ? (this.metadata.longitudes[col] - this.metadata.longitudes[17]) * 111 * Math.cos((((this.metadata.latitudes[0] + this.metadata.latitudes.at(-1)) / 2) * Math.PI) / 180)
                    : (col - 17) * 3;
                const z = this.hasTerrain
                    ? (this.metadata.latitudes[row] - this.metadata.latitudes[35]) * 111
                    : (row - 35) * 3;
                const y = this.hasTerrain
                    ? ((this.metadata.elevation_m[row][col] - minimum) / Math.max(1, maximum - minimum)) * 10
                    : 0;
                this.positions.set([x, y, z], index);
            }
        }
        this.indices = [];
        for (let row = 0; row < ROWS - 1; row += 1) {
            for (let col = 0; col < COLS - 1; col += 1) {
                const a = row * COLS + col;
                const b = a + 1;
                const c = a + COLS;
                const d = c + 1;
                this.indices.push(a, c, b, b, c, d);
            }
        }
        // OpenGL conserva el buffer de índices como 16 bits; esta malla tiene 2.450 vértices.
        this.indices = new Uint16Array(this.indices);
        this.normals = calculateNormals(this.positions, this.indices);
        this.colors = new Float32Array(ROWS * COLS * 3);
        this.selectedValues = new Float32Array(ROWS * COLS);
        this.positionBuffer = this._buffer(this.gl.ARRAY_BUFFER, this.positions);
        this.normalBuffer = this._buffer(this.gl.ARRAY_BUFFER, this.normals);
        this.colorBuffer = this._buffer(this.gl.ARRAY_BUFFER, this.colors);
        this.selectedBuffer = this._buffer(this.gl.ARRAY_BUFFER, this.selectedValues);
        this.indexBuffer = this._buffer(this.gl.ELEMENT_ARRAY_BUFFER, this.indices);
        this._updateColors();
    }

    _buffer(type, data) {
        const buffer = this.gl.createBuffer();
        this.gl.bindBuffer(type, buffer);
        this.gl.bufferData(type, data, type === this.gl.ELEMENT_ARRAY_BUFFER ? this.gl.STATIC_DRAW : this.gl.DYNAMIC_DRAW);
        return buffer;
    }

    _updateColors() {
        const config = CONFIG[this.variable];
        if (!this.colors || !this.colorBuffer || !this.selectedBuffer) return;
        for (let row = 0; row < ROWS; row += 1) {
            for (let col = 0; col < COLS; col += 1) {
                const cell = this.gridData[row][col];
                const offset = (row * COLS + col) * 3;
                const selectedOffset = row * COLS + col;
                this.selectedValues[selectedOffset] = row === this.selected.row && col === this.selected.col ? 1 : 0;
                let color = [0.18, 0.38, 0.39];
                if (cell) {
                    const normalized = (config.value(cell) - config.min) / (config.max - config.min);
                    color = mixColor(config.palette, normalized);
                    if (!this.hasTerrain) this.positions[offset + 1] = normalized * 11;
                }
                const heightAccent = this.hasTerrain
                    ? 0.9 + 0.1 * ((this.metadata.elevation_m[row][col] - this.minElevation) / Math.max(1, this.maxElevation - this.minElevation))
                    : 1;
                this.colors.set(color.map((channel) => channel * heightAccent), offset);
            }
        }

        if (!this.hasTerrain && this.positionBuffer && this.normalBuffer) {
            this.normals = calculateNormals(this.positions, this.indices);
            this.gl.bindBuffer(this.gl.ARRAY_BUFFER, this.positionBuffer);
            this.gl.bufferSubData(this.gl.ARRAY_BUFFER, 0, this.positions);
            this.gl.bindBuffer(this.gl.ARRAY_BUFFER, this.normalBuffer);
            this.gl.bufferSubData(this.gl.ARRAY_BUFFER, 0, this.normals);
        }
        this.gl.bindBuffer(this.gl.ARRAY_BUFFER, this.colorBuffer);
        this.gl.bufferSubData(this.gl.ARRAY_BUFFER, 0, this.colors);
        this.gl.bindBuffer(this.gl.ARRAY_BUFFER, this.selectedBuffer);
        this.gl.bufferSubData(this.gl.ARRAY_BUFFER, 0, this.selectedValues);
    }

    _bindEvents() {
        this.canvas.addEventListener('pointerdown', (event) => {
            this.drag = { x: event.clientX, y: event.clientY, moved: false };
            this.canvas.setPointerCapture(event.pointerId);
        });
        this.canvas.addEventListener('pointermove', (event) => {
            if (!this.drag) return;
            const dx = event.clientX - this.drag.x;
            const dy = event.clientY - this.drag.y;
            this.drag.moved ||= Math.abs(dx) + Math.abs(dy) > 4;
            this.rotation.y += dx * 0.008;
            this.rotation.x = Math.max(-1.35, Math.min(-0.12, this.rotation.x + dy * 0.006));
            this.drag.x = event.clientX;
            this.drag.y = event.clientY;
        });
        this.canvas.addEventListener('pointerup', (event) => {
            if (this.drag && !this.drag.moved) {
                const bounds = this.canvas.getBoundingClientRect();
                const point = this._cellFromScreen(event.clientX - bounds.left, event.clientY - bounds.top, bounds.width, bounds.height);
                if (point) {
                    this.focusSelectedCell(point.row, point.col);
                    this.onCellSelect?.(point.row, point.col);
                }
            }
            this.drag = null;
        });
        this.canvas.addEventListener('wheel', (event) => {
            event.preventDefault();
            this.zoom = Math.max(0.65, Math.min(1.9, this.zoom * (event.deltaY > 0 ? 0.92 : 1.08)));
        }, { passive: false });
    }

    _cellFromScreen(x, y, width, height) {
        const projection = perspective(Math.PI / 4, width / height, 0.1, 500);
        const view = lookAt([0, 43, 82], [0, 0, 0], [0, 1, 0]);
        const model = new Float32Array([
            Math.cos(this.rotation.y) * this.zoom, Math.sin(this.rotation.x) * Math.sin(this.rotation.y) * this.zoom, Math.cos(this.rotation.x) * Math.sin(this.rotation.y) * this.zoom, 0,
            0, Math.cos(this.rotation.x) * this.zoom, -Math.sin(this.rotation.x) * this.zoom, 0,
            -Math.sin(this.rotation.y) * this.zoom, Math.sin(this.rotation.x) * Math.cos(this.rotation.y) * this.zoom, Math.cos(this.rotation.x) * Math.cos(this.rotation.y) * this.zoom, 0,
            0, 0, 0, 1,
        ]);
        const matrix = multiply4(projection, multiply4(view, model));
        let nearest = null;
        for (let row = 0; row < ROWS; row += 1) {
            for (let col = 0; col < COLS; col += 1) {
                const index = (row * COLS + col) * 3;
                const [px, py, pz] = transformPoint(matrix, this.positions[index], this.positions[index + 1], this.positions[index + 2]);
                const screenX = (px * 0.5 + 0.5) * width;
                const screenY = (1 - (py * 0.5 + 0.5)) * height;
                const distance = Math.hypot(screenX - x, screenY - y);
                if (pz > -1 && pz < 1 && (!nearest || distance < nearest.distance)) nearest = { row, col, distance };
            }
        }
        return nearest && nearest.distance < Math.max(12, Math.min(width / COLS, height / ROWS) * 1.5) ? nearest : null;
    }

    updatePredictions(predictions) {
        this.gridData = Array.from({ length: ROWS }, () => Array(COLS).fill(null));
        for (const cell of predictions) this.gridData[cell.row][cell.col] = cell;
        this._updateColors();
    }

    updateTerrainMetadata(metadata) {
        const valid = Boolean(
            metadata?.latitudes?.length === ROWS
            && metadata?.longitudes?.length === COLS
            && metadata?.elevation_m?.length === ROWS
            && metadata.elevation_m.every((row) => row?.length === COLS && row.every(Number.isFinite))
        );
        if (!valid) return;
        for (const buffer of [this.positionBuffer, this.normalBuffer, this.colorBuffer, this.selectedBuffer, this.indexBuffer]) {
            this.gl.deleteBuffer(buffer);
        }
        this.metadata = metadata;
        this.hasTerrain = true;
        this._createMesh();
        this.updatePredictions(this.gridData.flat().filter(Boolean));
    }

    setVariable(variable) {
        if (CONFIG[variable]) { this.variable = variable; this._updateColors(); }
    }

    destroy() {
        if (this.frame) cancelAnimationFrame(this.frame);
        this.resizeObserver?.disconnect();
        this.gl?.getExtension('WEBGL_lose_context')?.loseContext();
    }

    setTheme(theme) { this.theme = theme; }

    focusSelectedCell(row, col) {
        this.selected = { row, col };
        this._updateColors();
    }

    resize() {
        const bounds = this.canvas.getBoundingClientRect();
        if (!bounds.width || !bounds.height) return;
        const ratio = Math.min(window.devicePixelRatio || 1, 2);
        this.canvas.width = Math.round(bounds.width * ratio);
        this.canvas.height = Math.round(bounds.height * ratio);
        this.gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    }

    _animate() {
        this._render();
        if (!this.reducedMotion) this.frame = requestAnimationFrame(() => this._animate());
    }

    _render() {
        const gl = this.gl;
        const bounds = this.canvas.getBoundingClientRect();
        if (!bounds.width || !bounds.height) return;
        const dark = this.theme === 'dark';
        gl.clearColor(...(dark ? [0.055, 0.10, 0.12, 1] : [0.92, 0.95, 0.92, 1]));
        gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
        gl.enable(gl.DEPTH_TEST);
        gl.disable(gl.CULL_FACE);
        gl.useProgram(this.program);
        const scale = this.zoom;
        const model = new Float32Array([
            Math.cos(this.rotation.y) * scale, Math.sin(this.rotation.x) * Math.sin(this.rotation.y) * scale, Math.cos(this.rotation.x) * Math.sin(this.rotation.y) * scale, 0,
            0, Math.cos(this.rotation.x) * scale, -Math.sin(this.rotation.x) * scale, 0,
            -Math.sin(this.rotation.y) * scale, Math.sin(this.rotation.x) * Math.cos(this.rotation.y) * scale, Math.cos(this.rotation.x) * Math.cos(this.rotation.y) * scale, 0,
            0, 0, 0, 1,
        ]);
        const projection = perspective(Math.PI / 4, bounds.width / bounds.height, 0.1, 500);
        const view = lookAt([0, 43, 82], [0, 0, 0], [0, 1, 0]);
        this._uniformMatrix('u_projection', projection);
        this._uniformMatrix('u_view', view);
        this._uniformMatrix('u_model', model);
        const light = gl.getUniformLocation(this.program, 'u_light');
        gl.uniform3fv(light, normalize([-0.5, 1, -0.7]));
        for (const [name, buffer, size] of [['position', this.positionBuffer, 3], ['a_normal', this.normalBuffer, 3], ['a_color', this.colorBuffer, 3], ['a_selected', this.selectedBuffer, 1]]) {
            gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
            const location = gl.getAttribLocation(this.program, name);
            gl.enableVertexAttribArray(location);
            gl.vertexAttribPointer(location, size, gl.FLOAT, false, 0, 0);
        }
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.indexBuffer);
        gl.drawElements(gl.TRIANGLES, this.indices.length, gl.UNSIGNED_SHORT, 0);
    }

    _uniformMatrix(name, value) {
        const location = this.gl.getUniformLocation(this.program, name);
        this.gl.uniformMatrix4fv(location, false, value);
    }
}
