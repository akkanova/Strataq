import { useEffect, useRef } from 'react';

import { getGlowColor, HexGlow, layOutCells, type HexLayout, type Rgb } from './hex-glow.ts';

/** A map of hexagonal cells, by rows from the top left, that glow by how busy they are compared with each other.
 *  `rates`: how often each cell is used, per second; `outlined`: the cells drawn as an outline instead of filled.
 *  It glows in its CSS `color`, and is always dark, as light on a white page would not show. */
export function HexMap(p: { rates: readonly number[]; outlined: readonly boolean[]; label: string }) {
    const canvas = useRef<HTMLCanvasElement>(null);
    const drawing = useRef<HexDrawing>(undefined);
    const count = p.rates.length;
    useEffect(() => {
        const d = drawing.current = new HexDrawing(canvas.current!, count);
        return () => d.stop();
    }, [count]);
    useEffect(() => drawing.current?.show(p.rates, p.outlined), [p.rates, p.outlined]);
    return <div className="hex-map"><canvas ref={canvas} role="img" aria-label={p.label}/></div>;
}

/** Draws a HexMap's canvas, again and again while anything glows. */
class HexDrawing {
    private readonly glow: HexGlow;
    private outlined: readonly boolean[] = [];
    private layout?: HexLayout & { width: number };
    private frame = 0;
    private drawnAt = 0;

    constructor(private readonly canvas: HTMLCanvasElement, count: number) {
        this.glow = new HexGlow(count);
    }

    show(rates: readonly number[], outlined: readonly boolean[]) {
        this.outlined = outlined;
        this.glow.setRates(rates);
        if (matchMedia('(prefers-reduced-motion: reduce)').matches) {
            this.stop();
            this.glow.settle();
            this.draw();
        } else if (!this.frame) {
            this.drawnAt = performance.now();
            this.frame = requestAnimationFrame(this.animate);
        }
    }

    stop() {
        cancelAnimationFrame(this.frame);
        this.frame = 0;
    }

    private readonly animate = (now: number) => {
        const seconds = (now - this.drawnAt) / 1000;
        let glows = true;
        if (seconds >= FRAME_SECONDS) {
            this.drawnAt = now;
            // (a hidden page gets no frames: what it missed is not made up for)
            glows = this.glow.advance(Math.min(seconds, 0.1));
            this.draw();
        }
        this.frame = glows ? requestAnimationFrame(this.animate) : 0;
    };

    private draw() {
        const g = this.canvas.getContext('2d');
        if (!g)
            return;
        const { centers, radius } = this.fitCanvas(g), { heat, flash, rings } = this.glow;
        const accent = readColor(this.canvas), halo = getGlowColor(0.64, accent);
        g.clearRect(0, 0, this.canvas.width, this.canvas.height);
        centers.forEach((c, i) => {
            traceHexagon(g, c, radius * 0.9);
            g.fillStyle = this.outlined[i] ? '#12161a' : '#262c30';
            g.fill();
            if (this.outlined[i]) {
                g.strokeStyle = '#56616c';
                g.stroke();
            }
        });
        centers.forEach((c, i) => {
            const light = Math.max(heat[i], flash[i] * 0.9);
            if (light < 0.04)
                return;
            const color = getGlowColor(0.3 + 0.56 * Math.min(1, heat[i] + flash[i] * 0.45), accent);
            fillHexagon(c, radius * 0.9, color, light * 1.15);
            g.globalCompositeOperation = 'lighter';
            if (flash[i] > 0.3)
                fillHexagon(c, radius * 0.5, getGlowColor(0.9, accent), (flash[i] - 0.3) * 0.8);
            if (light > 0.5)
                fillHexagon(c, radius * 2, halo, (light - 0.5) * 0.3);
            g.globalCompositeOperation = 'source-over';
        });
        for (const { cell, age } of rings) {
            g.globalAlpha = 0.28 * (1 - age) ** 2;
            g.strokeStyle = getGlowColor(0.86 - 0.16 * age, accent);
            traceHexagon(g, centers[cell], radius * (1.1 + age * 2.4));
            g.stroke();
        }
        g.globalAlpha = 1;

        function fillHexagon(center: { x: number; y: number }, size: number, color: string, alpha: number) {
            g!.globalAlpha = Math.min(1, alpha);
            g!.fillStyle = color;
            traceHexagon(g!, center, size);
            g!.fill();
        }
    }

    /** Fits the canvas and its cells to the width the page gives it now. */
    private fitCanvas(g: CanvasRenderingContext2D): HexLayout {
        const width = this.canvas.clientWidth, scale = Math.min(2, devicePixelRatio || 1);
        if (this.layout?.width !== width || this.canvas.width !== Math.round(width * scale)) {
            this.layout = { ...layOutCells(this.glow.count, width, CELL_PITCH), width };
            this.canvas.style.height = `${this.layout.height}px`;
            this.canvas.width = Math.round(width * scale);
            this.canvas.height = Math.round(this.layout.height * scale);
            g.setTransform(scale, 0, 0, scale, 0, 0);
        }
        return this.layout;
    }
}

/** At most about 40 frames a second. */
const FRAME_SECONDS = 0.024;
/** About how many pixels apart the cells are. */
const CELL_PITCH = 22;

/** Gets the CSS `color` of `element`, which browsers give as `rgb(122, 162, 255)`. */
function readColor(element: Element): Rgb {
    const [red = 255, green = 255, blue = 255] = getComputedStyle(element).color.match(/[\d.]+/g)?.map(Number) ?? [];
    return [red, green, blue];
}

function traceHexagon(g: CanvasRenderingContext2D, center: { x: number; y: number }, radius: number) {
    g.beginPath();
    for (let i = 0; i < 6; i++) {
        const angle = Math.PI / 3 * i - Math.PI / 2;
        g.lineTo(center.x + radius * Math.cos(angle), center.y + radius * Math.sin(angle));
    }
    g.closePath();
}
