import { describe, expect, it } from 'vitest';

import { ExpertUseHistory } from '../src/engine/expert-use-history.ts';
import { getGlowColor, HexGlow, layOutCells } from '../src/ui/common/hex-glow.ts';

describe('ExpertUseHistory', () => {
    it('has no map before the engine counts uses', () => {
        expect(new ExpertUseHistory().getMap()).toBeNull();
    });

    it('gives the uses per second over the last second, and 0 once the engine stops writing', () => {
        const history = makeHistory([0, 0], [50, 0], [100, 10]);
        expect(history.getMap()!.rates).toEqual([100, 10]);
        for (const seconds of [1.5, 2])
            history.add(seconds, makeUses([100, 10]));
        expect(history.getMap()!.rates).toEqual([0, 0]);
    });

    it('measures over a whole second when statuses come close together', () => {
        const history = makeHistory([0], [50], [100]);
        for (const seconds of [1.05, 1.1, 1.15])
            history.add(seconds, makeUses([100]));
        expect(history.getMap()!.rates[0]).toBeCloseTo(100 / 1.15, 1);
    });

    it('gives how much of the recent uses VRAM served, and keeps it while the engine is idle', () => {
        const history = new ExpertUseHistory();
        history.add(0, makeUses([1000, 0, 0], [0, 0, 0]));
        // A minute of writing later, the first uses hardly count
        for (let s = 1; s <= 60; s++)
            history.add(s, makeUses([1000 + 100 * s, 100 * s, 0], [100 * s, 50 * s, 0]));
        const { vramShares, vramShare } = history.getMap()!;
        expect(vramShares[0]).toBeCloseTo(1, 2);
        expect(vramShares[1]).toBeCloseTo(0.5, 2);
        expect(vramShares[2]).toBeNull();
        expect(vramShare).toBeCloseTo(0.75, 2);
        history.add(600, makeUses([7000, 6000, 0], [6000, 3000, 0]));
        expect(history.getMap()!.vramShares).toEqual(vramShares);
    });
});

describe('HexGlow', () => {
    const never = () => 1, always = () => 0;

    it('heats the busy cells, compared with the others, and cools when the rates stop', () => {
        const glow = new HexGlow(10);
        glow.setRates([5, 5, 5, 5, 5, 5, 5, 5, 50, 100]);
        run(glow, 3, never);
        expect(glow.heat[0]).toBe(0);
        expect(glow.heat[8]).toBeCloseTo(45 / 95, 2);
        expect(glow.heat[9]).toBeCloseTo(1, 2);
        glow.setRates(new Array(10).fill(0));
        expect(run(glow, 1, never)).toBe(true);
        expect(run(glow, 20, never)).toBe(false);
    });

    it('flashes only cells in use, about 70 times a second at most in all', () => {
        const glow = new HexGlow(4);
        glow.setRates([0, 100, 0, 0]);
        glow.advance(0.02, always);
        expect([...glow.flash]).toEqual([0, 1, 0, 0]);
        glow.setRates([0, 3e6, 1e6, 0]);
        const count = (chance: number) => {
            glow.advance(0.001, () => chance);
            return glow.flash.filter(f => f === 1).length;
        };
        // The second cell's chance in a millisecond is 70 a second times its 3/4 of the uses
        expect(count(0.0524)).toBe(1);
        expect(count(0.0526)).toBe(0);
    });

    it('settles at once without flashes for readers who want less motion', () => {
        const glow = new HexGlow(2);
        glow.setRates([0, 10]);
        glow.advance(0.02, always);
        glow.settle();
        expect([...glow.heat]).toEqual([0, 1]);
        expect([...glow.flash]).toEqual([0, 0]);
    });

    function run(glow: HexGlow, seconds: number, random: () => number) {
        let glows = true;
        for (let at = 0; at < seconds; at += 0.05)
            glows = glow.advance(0.05, random);
        return glows;
    }
});

describe('layOutCells', () => {
    it('makes full rows near the wanted pitch, inside the box', () => {
        const { columns, radius, height, centers } = layOutCells(576, 940, 22);
        expect(columns).toBe(48);
        expect(centers).toHaveLength(576);
        for (const { x, y } of centers) {
            expect(x - radius * Math.sqrt(3) / 2).toBeGreaterThan(-1e-6);
            expect(x + radius * Math.sqrt(3) / 2).toBeLessThan(940 + 1e-6);
            expect(y + radius).toBeLessThan(height + 1e-6);
        }
    });

    it('leaves the last row short when no full rows fit, and takes a box without width', () => {
        expect(layOutCells(577, 440, 22).columns).toBe(20);
        expect(layOutCells(576, 0, 22).columns).toBe(1);
    });
});

describe('getGlowColor', () => {
    it('goes from ash over the accent colour to nearly white, and stays within them', () => {
        const colors = [-1, 0, 0.64, 1, 2].map(heat => getGlowColor(heat, [122, 162, 255]));
        expect(colors).toEqual(['rgb(42,51,60)', 'rgb(42,51,60)', 'rgb(122,162,255)', 'rgb(222,232,255)',
            'rgb(222,232,255)']);
    });
});

function makeHistory(...uses: number[][]) {
    const history = new ExpertUseHistory();
    uses.forEach((u, i) => history.add(i / 2, makeUses(u)));
    return history;
}

function makeUses(uses: number[], vramUses = uses) {
    return { experts: uses.length * 10, uses, vram_uses: vramUses };
}
