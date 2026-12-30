/** The moving parts of a HexMap, apart from drawing: how hot each cell is, its flashes and the rings around some.
 *  The motion and its timing follow the expert map of Basalt's console (https://github.com/jesdga95/basalt, MIT;
 *  engine/third_party/basalt-ampere/NOTICE.md). */
export class HexGlow {
    /** Per cell, 0 to 1: how busy it is compared with the others. Rises fast and cools slowly. */
    readonly heat: Float32Array;
    /** Per cell, 1 as it flashes, then fading to 0. */
    readonly flash: Float32Array;
    /** Rings that widen around cells which flashed; `age` goes from 0 to 1. */
    rings: { cell: number; age: number }[] = [];
    private rates: readonly number[];
    private targets: number[];
    private totalRate = 0;

    constructor(readonly count: number) {
        this.heat = new Float32Array(count);
        this.flash = new Float32Array(count);
        this.rates = this.targets = new Array<number>(count).fill(0);
    }

    /** Sets how often each cell is used, per second. */
    setRates(rates: readonly number[]) {
        this.rates = rates;
        this.targets = getHeats(rates);
        this.totalRate = rates.reduce((a, b) => a + b, 0);
    }

    /** Moves on by `seconds` and tells whether anything still glows or will. A cell flashes at random moments, in
     *  proportion to its rate: the real uses are far too many to show one by one. */
    advance(seconds: number, random = Math.random): boolean {
        const rise = 1 - Math.exp(-seconds / 0.25), cool = 1 - Math.exp(-seconds / 1.4);
        const fade = Math.exp(-seconds / 0.28);
        const flashesPerUse = Math.min(1, MOST_FLASHES_PER_SECOND / Math.max(1, this.totalRate));
        this.rings = this.rings.map(r => ({ ...r, age: r.age + seconds / 0.9 })).filter(r => r.age < 1);
        let glows = this.totalRate > 0 || this.rings.length > 0;
        for (let i = 0; i < this.count; i++) {
            const change = this.targets[i] - this.heat[i];
            this.heat[i] += change * (change > 0 ? rise : cool);
            this.flash[i] *= fade;
            if (this.rates[i] > 0 && random() < this.rates[i] * flashesPerUse * seconds) {
                this.flash[i] = 1;
                if (this.targets[i] > 0.6 && this.rings.length < MOST_RINGS && random() < 0.12)
                    this.rings.push({ cell: i, age: 0 });
            }
            glows ||= Math.max(this.heat[i], this.flash[i]) > 0.01;
        }
        return glows;
    }

    /** Shows the rates at once, without flashes, for readers who asked for less motion. */
    settle() {
        this.heat.set(this.targets);
        this.flash.fill(0);
        this.rings = [];
    }
}

const MOST_FLASHES_PER_SECOND = 70;
const MOST_RINGS = 10;

/** Gets how hot each cell is, 0 to 1, by comparing the rates: nearly every cell is used all the time, so the quietest
 *  30% stay dark and the busiest 3% glow fully. */
function getHeats(rates: readonly number[]): number[] {
    const sorted = [...rates].sort((a, b) => a - b);
    const low = sorted[Math.floor(sorted.length * 0.3)] ?? 0;
    const high = sorted[Math.floor(sorted.length * 0.97)] ?? 0;
    return rates.map(r => Math.min(1, Math.max(0, r - low) / Math.max(1, high - low)));
}

/** Where a HexMap's cells are: rows from the top, each second row half a cell to the right. */
export interface HexLayout {
    columns: number;
    /** From a cell's middle to its corners. */
    radius: number;
    height: number;
    centers: { x: number; y: number }[];
}

/** Places `count` cells in a box `width` wide, about `pitch` apart, in full rows where the count allows it. */
export function layOutCells(count: number, width: number, pitch: number): HexLayout {
    const wanted = Math.max(1, Math.min(count, Math.round(width / pitch)));
    const full = Array.from({ length: count }, (_, i) => i + 1).filter(c => count % c === 0)
        .reduce((best, c) => Math.abs(c - wanted) < Math.abs(best - wanted) ? c : best, 1);
    const columns = Math.abs(full - wanted) <= wanted / 3 ? full : wanted;
    const step = width / (columns + 0.5), radius = step / Math.sqrt(3);
    const centers = Array.from({ length: count }, (_, i) => {
        const row = Math.floor(i / columns);
        return { x: (i % columns + (row % 2 ? 1 : 0.5)) * step, y: radius * (1 + 1.5 * row) };
    });
    return { columns, radius, height: radius * (0.5 + 1.5 * Math.ceil(count / columns)), centers };
}

export type Rgb = readonly [red: number, green: number, blue: number];

/** Gets the colour of `heat` (0 to 1) as `rgb(...)`: from ash over dark shades of `accent` and `accent` itself to
 *  nearly white. */
export function getGlowColor(heat: number, accent: Rgb): string {
    const at = Math.min(1, Math.max(0, heat));
    const next = Math.max(1, GLOW_STOPS.findIndex(s => s.heat >= at));
    const from = GLOW_STOPS[next - 1], to = GLOW_STOPS[next];
    const a = mix(from.base, accent, from.accent), b = mix(to.base, accent, to.accent);
    return `rgb(${mix(a, b, (at - from.heat) / (to.heat - from.heat)).map(Math.round).join(',')})`;
}

const ASH: Rgb = [42, 51, 60], BLACK: Rgb = [0, 0, 0], WHITE: Rgb = [255, 255, 255];
/** The glow's colours: at `heat`, `accent` parts of the accent colour in `base`. */
const GLOW_STOPS: { heat: number; base: Rgb; accent: number }[] = [
    { heat: 0, base: ASH, accent: 0 }, { heat: 0.3, base: BLACK, accent: 0.32 },
    { heat: 0.48, base: BLACK, accent: 0.65 }, { heat: 0.64, base: BLACK, accent: 1 },
    { heat: 0.82, base: WHITE, accent: 0.7 }, { heat: 1, base: WHITE, accent: 0.25 }];

function mix(a: Rgb, b: Rgb, partOfB: number): Rgb {
    const blend = (i: 0 | 1 | 2) => a[i] + (b[i] - a[i]) * partOfB;
    return [blend(0), blend(1), blend(2)];
}
