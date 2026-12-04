/**
 * Explorador accesible de la malla WRF 70 × 35.
 *
 * La API entrega valores por fila y columna, pero todavía no incluye límites
 * geográficos ni el DEM. Por eso este componente dibuja la grilla de predicción
 * y no la presenta como un mapa geográfico ni inventa coordenadas o elevaciones.
 */

const ROWS = 70;
const COLS = 35;

const VARIABLE_CONFIG = {
    T: {
        label: 'Temperatura',
        min: -4,
        max: 24,
        value: (cell) => cell.T - 273.15,
        palette: [
            [15, 43, 82],
            [32, 112, 158],
            [59, 184, 190],
            [240, 210, 113],
            [224, 119, 70],
        ],
    },
    RH: {
        label: 'Humedad relativa',
        min: 0,
        max: 100,
        value: (cell) => cell.RH,
        palette: [
            [239, 225, 193],
            [151, 211, 203],
            [64, 158, 183],
            [38, 91, 145],
        ],
    },
    WIND: {
        label: 'Velocidad del viento',
        min: 0,
        max: 12,
        value: (cell) => Math.hypot(cell.U, cell.V),
        palette: [
            [224, 236, 226],
            [100, 197, 183],
            [54, 129, 173],
            [110, 91, 170],
        ],
    },
};

function interpolateColor(palette, amount) {
    const scaled = Math.max(0, Math.min(0.9999, amount)) * (palette.length - 1);
    const index = Math.floor(scaled);
    const mix = scaled - index;
    const start = palette[index];
    const end = palette[index + 1] || start;
    const channels = start.map((channel, i) => Math.round(channel + (end[i] - channel) * mix));

    return `rgb(${channels.join(' ')})`;
}

export class CordilleraGridMap {
    constructor(canvas, onCellSelect, initialTheme = 'light') {
        if (!(canvas instanceof HTMLCanvasElement)) {
            throw new Error('No se encontró el lienzo de la grilla');
        }

        this.canvas = canvas;
        this.context = canvas.getContext('2d');
        this.onCellSelect = onCellSelect;
        this.theme = initialTheme;
        this.activeVar = 'T';
        this.showVectors = false;
        this.animateWind = false;
        this.animationFrame = null;
        this.animationPhase = 0;
        this.zoom = 1;
        this.pan = { x: 0, y: 0 };
        this.drag = null;
        this.selectedCell = { row: 32, col: 16 };
        this.gridData = Array.from({ length: ROWS }, () => Array(COLS).fill(null));
        this.layout = null;

        this._bindEvents();
        this.resizeObserver = new ResizeObserver(() => this.render());
        this.resizeObserver.observe(this.canvas.parentElement);
        this.render();
    }

    setTheme(theme) {
        this.theme = theme === 'dark' ? 'dark' : 'light';
        this.render();
    }

    updatePredictions(predictions) {
        this.gridData = Array.from({ length: ROWS }, () => Array(COLS).fill(null));

        for (const item of predictions) {
            if (item.row >= 0 && item.row < ROWS && item.col >= 0 && item.col < COLS) {
                this.gridData[item.row][item.col] = item;
            }
        }

        this.render();
    }

    setVariable(variable) {
        if (!VARIABLE_CONFIG[variable]) return;
        this.activeVar = variable;
        this.render();
    }

    toggleWindVectors() {
        this.showVectors = !this.showVectors;
        this.render();
        return this.showVectors;
    }

    toggleWindAnimation() {
        this.animateWind = !this.animateWind;
        if (this.animateWind && !this.animationFrame) this._animateWind();
        if (!this.animateWind && this.animationFrame) {
            cancelAnimationFrame(this.animationFrame);
            this.animationFrame = null;
        }
        this.render();
        return this.animateWind;
    }

    setZoom(zoom) {
        this.zoom = Math.max(1, Math.min(4, Number(zoom) || 1));
        if (this.zoom === 1) this.pan = { x: 0, y: 0 };
        this.render();
        return this.zoom;
    }

    resetZoom() {
        this.zoom = 1;
        this.pan = { x: 0, y: 0 };
        this.render();
        return this.zoom;
    }

    _animateWind() {
        if (!this.animateWind || window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
            this.animationFrame = null;
            return;
        }
        this.animationPhase = (this.animationPhase + 0.035) % 1;
        this.render();
        this.animationFrame = requestAnimationFrame(() => this._animateWind());
    }

    focusSelectedCell() {
        this.selectCell(this.selectedCell.row, this.selectedCell.col);
    }

    selectCell(row, col) {
        this.selectedCell = {
            row: Math.max(0, Math.min(ROWS - 1, Number(row) || 0)),
            col: Math.max(0, Math.min(COLS - 1, Number(col) || 0)),
        };
        this._updateAccessibleLabel();
        this.render();
    }

    _bindEvents() {
        this.canvas.addEventListener('pointerdown', (event) => {
            this.canvas.setPointerCapture(event.pointerId);
            this.drag = { x: event.clientX, y: event.clientY, moved: false, panX: this.pan.x, panY: this.pan.y };
        });

        this.canvas.addEventListener('pointermove', (event) => {
            if (!this.drag) return;
            const dx = event.clientX - this.drag.x;
            const dy = event.clientY - this.drag.y;
            if (Math.hypot(dx, dy) > 4) this.drag.moved = true;
            if (this.zoom > 1) {
                this.pan.x = this.drag.panX + dx;
                this.pan.y = this.drag.panY + dy;
                this.render();
            }
        });

        this.canvas.addEventListener('pointerup', (event) => {
            const drag = this.drag;
            this.drag = null;
            if (drag?.moved) return;
            if (!this.layout) return;
            const bounds = this.canvas.getBoundingClientRect();
            const x = event.clientX - bounds.left;
            const y = event.clientY - bounds.top;
            const { left, top, cellWidth, cellHeight } = this.layout;
            const col = Math.floor((x - left) / cellWidth);
            const rowFromNorth = Math.floor((y - top) / cellHeight);

            if (col < 0 || col >= COLS || rowFromNorth < 0 || rowFromNorth >= ROWS) return;

            const row = ROWS - 1 - rowFromNorth;
            this.selectCell(row, col);
            this.onCellSelect?.(row, col);
        });

        this.canvas.addEventListener('pointercancel', () => { this.drag = null; });
        this.canvas.addEventListener('wheel', (event) => {
            event.preventDefault();
            const nextZoom = Math.max(1, Math.min(4, this.zoom * (event.deltaY < 0 ? 1.15 : 0.87)));
            if (nextZoom === this.zoom) return;
            const bounds = this.canvas.getBoundingClientRect();
            const pointerX = event.clientX - bounds.left - bounds.width / 2;
            const pointerY = event.clientY - bounds.top - bounds.height / 2;
            const factor = nextZoom / this.zoom - 1;
            this.pan.x -= pointerX * factor;
            this.pan.y -= pointerY * factor;
            this.zoom = nextZoom;
            if (this.zoom === 1) this.pan = { x: 0, y: 0 };
            this.render();
        }, { passive: false });

        this.canvas.addEventListener('keydown', (event) => {
            const moves = {
                ArrowUp: [1, 0],
                ArrowDown: [-1, 0],
                ArrowRight: [0, 1],
                ArrowLeft: [0, -1],
            };
            const move = moves[event.key];
            if (!move) return;

            event.preventDefault();
            const row = this.selectedCell.row + move[0];
            const col = this.selectedCell.col + move[1];
            this.selectCell(row, col);
            this.onCellSelect?.(this.selectedCell.row, this.selectedCell.col);
        });
    }

    _updateAccessibleLabel() {
        const cell = this.gridData[this.selectedCell.row]?.[this.selectedCell.col];
        const config = VARIABLE_CONFIG[this.activeVar];
        const value = cell ? config.value(cell).toFixed(1) : 'sin dato';
        const suffix = this.activeVar === 'T' ? 'grados Celsius' : this.activeVar === 'RH' ? 'por ciento' : 'metros por segundo';
        this.canvas.setAttribute(
            'aria-label',
            `Grilla WRF, 70 filas por 35 columnas. Celda seleccionada: fila ${this.selectedCell.row}, columna ${this.selectedCell.col}. ${config.label}: ${value} ${suffix}. Usa las flechas del teclado para cambiar de celda.`,
        );
    }

    render() {
        const bounds = this.canvas.getBoundingClientRect();
        if (!bounds.width || !bounds.height) return;

        const ratio = Math.min(window.devicePixelRatio || 1, 3);
        this.canvas.width = Math.round(bounds.width * ratio);
        this.canvas.height = Math.round(bounds.height * ratio);
        this.context.setTransform(ratio, 0, 0, ratio, 0, 0);

        const ctx = this.context;
        const width = bounds.width;
        const height = bounds.height;
        const margin = { top: 58, right: 36, bottom: 36, left: 42 };
        const cellSize = Math.min(
            (width - margin.left - margin.right) / COLS,
            (height - margin.top - margin.bottom) / ROWS,
        );
        const cellWidth = cellSize * this.zoom;
        const cellHeight = cellSize * this.zoom;
        const mapWidth = cellWidth * COLS;
        const mapHeight = cellHeight * ROWS;
        const left = (width - mapWidth) / 2 + this.pan.x;
        const top = margin.top + (height - margin.top - margin.bottom - mapHeight) / 2 + this.pan.y;
        const dark = this.theme === 'dark';
        const config = VARIABLE_CONFIG[this.activeVar];

        ctx.clearRect(0, 0, width, height);
        ctx.fillStyle = dark ? '#111d22' : '#f5f7f2';
        ctx.fillRect(0, 0, width, height);

        this.layout = { left, top, cellWidth, cellHeight };
        this._drawAxisLabels(ctx, width, height, margin, dark);

        for (let rowFromNorth = 0; rowFromNorth < ROWS; rowFromNorth += 1) {
            const row = ROWS - 1 - rowFromNorth;
            for (let col = 0; col < COLS; col += 1) {
                const cell = this.gridData[row][col];
                const value = cell ? config.value(cell) : null;
                const amount = value === null ? null : (value - config.min) / (config.max - config.min);
                const x = left + col * cellWidth;
                const y = top + rowFromNorth * cellHeight;

                ctx.fillStyle = amount === null
                    ? (dark ? '#1d2b30' : '#dce3dd')
                    : interpolateColor(config.palette, amount);
                ctx.fillRect(x, y, Math.ceil(cellWidth), Math.ceil(cellHeight));

                if ((this.showVectors || this.animateWind) && cell && rowFromNorth % 7 === 3 && col % 5 === 2) {
                    this._drawWindVector(ctx, cell, x + cellWidth / 2, y + cellHeight / 2, dark, this.animateWind ? this.animationPhase : 0);
                }
            }
        }

        this._drawSelection(ctx, left, top, cellWidth, cellHeight);
        this._updateAccessibleLabel();
    }

    _drawAxisLabels(ctx, width, height, margin, dark) {
        ctx.fillStyle = dark ? '#b7c8cc' : '#52666a';
        ctx.font = '600 12px Inter, system-ui, sans-serif';
        ctx.textBaseline = 'middle';
        ctx.textAlign = 'center';
        ctx.fillText('NORTE · fila 69', width / 2, 14);
        ctx.fillText('SUR · fila 0', width / 2, height - 12);
        ctx.save();
        ctx.translate(13, height / 2);
        ctx.rotate(-Math.PI / 2);
        ctx.fillText('70 filas · separación aproximada 3 km', 0, 0);
        ctx.restore();

        ctx.textAlign = 'left';
        ctx.fillText('O', margin.left, height - 12);
        ctx.textAlign = 'right';
        ctx.fillText('E', width - margin.right, height - 12);
    }

    _drawSelection(ctx, left, top, cellWidth, cellHeight) {
        const rowFromNorth = ROWS - 1 - this.selectedCell.row;
        const x = left + this.selectedCell.col * cellWidth;
        const y = top + rowFromNorth * cellHeight;
        const color = this.theme === 'dark' ? '#ffffff' : '#102d34';

        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = 2.5;
        ctx.shadowColor = this.theme === 'dark' ? 'rgba(0,0,0,.8)' : 'rgba(255,255,255,.9)';
        ctx.shadowBlur = 5;
        ctx.strokeRect(x + 0.75, y + 0.75, Math.max(1, cellWidth - 1.5), Math.max(1, cellHeight - 1.5));
        ctx.restore();
    }

    _drawWindVector(ctx, cell, x, y, dark, phase = 0) {
        const scale = 2.2;
        const dx = Math.max(-8, Math.min(8, cell.U * scale));
        const dy = Math.max(-8, Math.min(8, -cell.V * scale));
        const color = dark ? 'rgba(255,255,255,.88)' : 'rgba(17,39,45,.82)';

        ctx.save();
        ctx.strokeStyle = color;
        ctx.fillStyle = color;
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        const travel = (phase - 0.5) * 2;
        ctx.moveTo(x - dx * 0.45 + dx * travel, y - dy * 0.45 + dy * travel);
        ctx.lineTo(x + dx * 0.45 + dx * travel, y + dy * 0.45 + dy * travel);
        ctx.stroke();
        ctx.translate(x + dx * 0.45, y + dy * 0.45);
        ctx.rotate(Math.atan2(dy, dx));
        ctx.beginPath();
        ctx.moveTo(0, 0);
        ctx.lineTo(-3.5, -2);
        ctx.lineTo(-3.5, 2);
        ctx.closePath();
        ctx.fill();
        ctx.restore();
    }
}
