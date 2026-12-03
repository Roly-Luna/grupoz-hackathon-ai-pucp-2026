/**
 * Visualizador 3D de la malla WRF (70 filas Sur-Norte × 35 columnas Oeste-Este)
 * sobre una superficie topográfica referencial de la Cordillera Blanca.
 */

const ROWS = 70;
const COLS = 35;

export class CordilleraTerrain3D {
    constructor(canvas, onCellSelect, initialTheme = 'light') {
        if (!window.THREE) {
            throw new Error('Three.js no está disponible');
        }
        this.canvas = canvas;
        this.onCellSelect = onCellSelect;
        this.theme = initialTheme;
        this.activeVar = 'T';
        this.showVectors = true;
        this.selectedCell = { row: 32, col: 16 };
        this.gridData = null;
        this.gridHelper = null;
        this.demGrid = this._buildSyntheticDEM();

        this._initScene();
        this._buildTerrainMesh();
        this._buildSelectionMarker();
        this._bindEvents();
        this._animate();
    }

    _buildSyntheticDEM() {
        const dem = Array.from({ length: ROWS }, () => new Float32Array(COLS));
        for (let r = 0; r < ROWS; r++) {
            for (let c = 0; c < COLS; c++) {
                // Eje cordillerano desplazado ligeramente hacia el este (col ~18-21)
                const crest = 19 + Math.sin(r * 0.09) * 2.8;
                const d = Math.abs(c - crest);
                const mainPeak = 5550 * Math.exp(-(d * d) / 42);
                const subRange = 1600 * Math.exp(-Math.pow(c - 7, 2) / 28);
                const valleyCarve = -650 * Math.exp(-Math.pow(c - 13, 2) / 10);
                const elev = Math.max(180, Math.min(5782, 450 + mainPeak + subRange + valleyCarve));
                dem[r][c] = elev;
            }
        }
        return dem;
    }

    getElevation(row, col) {
        return Math.round(this.demGrid[row]?.[col] ?? 3050);
    }

    _initScene() {
        this.scene = new THREE.Scene();

        const width = this.canvas.clientWidth || 640;
        const height = this.canvas.clientHeight || 520;

        this.camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 500);
        this.camera.position.set(42, 34, 48);

        this.renderer = new THREE.WebGLRenderer({
            canvas: this.canvas,
            antialias: true,
            alpha: true,
        });
        this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
        this.renderer.setSize(width, height, false);

        this.controls = new THREE.OrbitControls(this.camera, this.renderer.domElement);
        this.controls.enableDamping = true;
        this.controls.dampingFactor = 0.07;
        this.controls.maxPolarAngle = Math.PI * 0.48;
        this.controls.minDistance = 18;
        this.controls.maxDistance = 110;

        const ambient = new THREE.AmbientLight(0xffffff, 0.78);
        const dirLight = new THREE.DirectionalLight(0xffffff, 0.65);
        dirLight.position.set(30, 55, 25);
        this.scene.add(ambient, dirLight);

        this._rebuildGridHelper();

        this.raycaster = new THREE.Raycaster();
        this.pointer = new THREE.Vector2();
    }

    _rebuildGridHelper() {
        if (this.gridHelper) {
            this.scene.remove(this.gridHelper);
            this.gridHelper.geometry?.dispose();
            this.gridHelper.material?.dispose();
        }
        const isDark = this.theme === 'dark';
        const centerColor = isDark ? 0x355058 : 0x9aa69e;
        const gridColor = isDark ? 0x1e2e33 : 0xc9d1cc;
        this.gridHelper = new THREE.GridHelper(76, 19, centerColor, gridColor);
        this.gridHelper.position.y = -0.2;
        this.scene.add(this.gridHelper);
    }

    setTheme(theme) {
        if (this.theme === theme) return;
        this.theme = theme;
        this._rebuildGridHelper();
        this._rebuildWindArrows();
    }

    _buildTerrainMesh() {
        // PlaneGeometry con (COLS - 1) x (ROWS - 1) segmentos para mapear 1:1 cada celda WRF
        const geometry = new THREE.PlaneGeometry(COLS, ROWS, COLS - 1, ROWS - 1);
        geometry.rotateX(-Math.PI / 2);

        const pos = geometry.attributes.position;
        const colors = new Float32Array(pos.count * 3);

        for (let i = 0; i < pos.count; i++) {
            const col = i % COLS;
            // En Three.js PlaneGeometry tras rotateX(-PI/2), la fila 0 queda en +Z (Sur) y fila 69 en -Z (Norte)
            const rowFromNorth = Math.floor(i / COLS);
            const wrfRow = ROWS - 1 - rowFromNorth;
            const elev = this.demGrid[wrfRow][col];
            pos.setY(i, (elev / 5800) * 14);
        }

        geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
        geometry.computeVertexNormals();

        const material = new THREE.MeshStandardMaterial({
            vertexColors: true,
            roughness: 0.72,
            metalness: 0.06,
            flatShading: false,
        });

        this.mesh = new THREE.Mesh(geometry, material);
        this.scene.add(this.mesh);

        // Grupo para flechas de viento (U, V)
        this.windGroup = new THREE.Group();
        this.scene.add(this.windGroup);

        this._recolorMesh();
    }

    _buildSelectionMarker() {
        const markerGeo = new THREE.CylinderGeometry(0.32, 0.32, 3.2, 16);
        const markerMat = new THREE.MeshBasicMaterial({ color: 0xc85a32 });
        this.marker = new THREE.Mesh(markerGeo, markerMat);
        this.scene.add(this.marker);
        this.selectCell(this.selectedCell.row, this.selectedCell.col);
    }

    updatePredictions(predictionsArray) {
        const matrix = Array.from({ length: ROWS }, () => new Array(COLS).fill(null));
        for (const item of predictionsArray) {
            if (matrix[item.row]) {
                matrix[item.row][item.col] = item;
            }
        }
        this.gridData = matrix;
        this._recolorMesh();
        this._rebuildWindArrows();
    }

    setVariable(varName) {
        this.activeVar = varName;
        this._recolorMesh();
    }

    toggleVectors() {
        this.showVectors = !this.showVectors;
        this.windGroup.visible = this.showVectors;
        return this.showVectors;
    }

    resetCamera() {
        this.camera.position.set(42, 34, 48);
        this.controls.target.set(0, 3, 0);
        this.controls.update();
    }

    selectCell(row, col) {
        this.selectedCell = { row, col };
        const x = col - (COLS - 1) / 2;
        const z = (ROWS - 1) / 2 - row;
        const y = (this.demGrid[row][col] / 5800) * 14 + 1.6;
        this.marker.position.set(x, y, z);
    }

    _recolorMesh() {
        const pos = this.mesh.geometry.attributes.position;
        const colorAttr = this.mesh.geometry.attributes.color;
        const color = new THREE.Color();

        for (let i = 0; i < pos.count; i++) {
            const col = i % COLS;
            const rowFromNorth = Math.floor(i / COLS);
            const row = ROWS - 1 - rowFromNorth;

            let t = 0.5;
            const cell = this.gridData?.[row]?.[col];

            if (this.activeVar === 'DEM' || !cell) {
                t = this.demGrid[row][col] / 5800;
            } else if (this.activeVar === 'T') {
                const tempC = cell.T - 273.15;
                t = (tempC + 4) / 28; // -4°C a 24°C
            } else if (this.activeVar === 'RH') {
                t = cell.RH / 100;
            } else if (this.activeVar === 'WIND') {
                const speed = Math.hypot(cell.U, cell.V);
                t = speed / 12;
            }

            t = Math.max(0, Math.min(1, t));
            this._applyPalette(color, t, this.activeVar);
            colorAttr.setXYZ(i, color.r, color.g, color.b);
        }

        colorAttr.needsUpdate = true;
    }

    _applyPalette(color, t, mode) {
        if (mode === 'DEM') {
            if (t < 0.45) {
                color.setRGB(0.22 + t * 0.4, 0.44 + t * 0.2, 0.34);
            } else if (t < 0.78) {
                color.setRGB(0.45 + (t - 0.45), 0.45 + (t - 0.45), 0.44 + (t - 0.45));
            } else {
                color.setRGB(0.92, 0.96, 0.98);
            }
            return;
        }

        if (mode === 'RH') {
            color.setHSL(0.52 - (1 - t) * 0.38, 0.62, 0.72 - t * 0.36);
            return;
        }

        const hue = (1 - t) * 0.62;
        color.setHSL(hue, 0.68, 0.48);
    }

    _rebuildWindArrows() {
        while (this.windGroup.children.length > 0) {
            const arrow = this.windGroup.children[0];
            this.windGroup.remove(arrow);
            arrow.line?.geometry?.dispose();
            arrow.line?.material?.dispose();
            arrow.cone?.geometry?.dispose();
            arrow.cone?.material?.dispose();
        }
        if (!this.gridData) return;

        const arrowColor = this.theme === 'dark' ? 0xd8f3ed : 0x131c1a;

        for (let r = 3; r < ROWS; r += 5) {
            for (let c = 3; c < COLS; c += 5) {
                const cell = this.gridData[r]?.[c];
                if (!cell) continue;

                const speed = Math.hypot(cell.U, cell.V);
                if (speed < 0.2) continue;

                // U positivo = hacia el Este (+X); V positivo = hacia el Norte (-Z)
                const dir = new THREE.Vector3(cell.U, 0, -cell.V).normalize();
                const x = c - (COLS - 1) / 2;
                const z = (ROWS - 1) / 2 - r;
                const y = (this.demGrid[r][c] / 5800) * 14 + 0.45;

                const length = Math.min(2.6, 0.7 + speed * 0.22);
                const arrow = new THREE.ArrowHelper(dir, new THREE.Vector3(x, y, z), length, arrowColor, 0.45, 0.3);
                this.windGroup.add(arrow);
            }
        }
    }

    _resizeToContainer() {
        const parent = this.canvas.parentElement;
        if (!parent) return;
        const w = parent.clientWidth;
        const h = parent.clientHeight;
        if (w <= 0 || h <= 0) return;
        this.camera.aspect = w / h;
        this.camera.updateProjectionMatrix();
        this.renderer.setSize(w, h, false);
    }

    _bindEvents() {
        if (window.ResizeObserver && this.canvas.parentElement) {
            this.resizeObserver = new ResizeObserver(() => this._resizeToContainer());
            this.resizeObserver.observe(this.canvas.parentElement);
        } else {
            window.addEventListener('resize', () => this._resizeToContainer());
        }

        let downX = 0;
        let downY = 0;

        this.canvas.addEventListener('pointerdown', (event) => {
            downX = event.clientX;
            downY = event.clientY;
        });

        this.canvas.addEventListener('pointerup', (event) => {
            // Evitar seleccionar celda cuando el usuario solo rotó la cámara
            if (Math.hypot(event.clientX - downX, event.clientY - downY) > 6) return;

            const rect = this.canvas.getBoundingClientRect();
            this.pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
            this.pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;

            this.raycaster.setFromCamera(this.pointer, this.camera);
            const hits = this.raycaster.intersectObject(this.mesh);
            if (hits.length > 0) {
                const pt = hits[0].point;
                const col = Math.max(0, Math.min(COLS - 1, Math.round(pt.x + (COLS - 1) / 2)));
                const row = Math.max(0, Math.min(ROWS - 1, Math.round((ROWS - 1) / 2 - pt.z)));
                this.selectCell(row, col);
                if (typeof this.onCellSelect === 'function') {
                    this.onCellSelect(row, col);
                }
            }
        });
    }

    _animate() {
        requestAnimationFrame(() => this._animate());
        this.controls.update();
        this.renderer.render(this.scene, this.camera);
    }
}
