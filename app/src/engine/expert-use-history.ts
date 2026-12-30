import { type ExpertMap, type ExpertUses } from '../base/engine-types.ts';

/** Turns the totals of an engine's statuses (EngineStatus' `expert_uses`) into the Activity page's expert map: how
 *  often each group of experts was used in the last second, and how much of its recent use VRAM served. */
export class ExpertUseHistory {
    /** The totals of the last second's statuses and of the one before them, oldest first. */
    private readonly samples: { seconds: number; totals: ExpertUses }[] = [];
    /** Per cell, its uses and those served from VRAM. Old uses fade as new ones come, so that an idle engine keeps
     *  the shares of its last answer. */
    private uses: number[] = [];
    private vramUses: number[] = [];

    /** Takes the totals of the status written `seconds` after the engine started. */
    add(seconds: number, totals: ExpertUses) {
        const last = this.samples.at(-1);
        const added = totals.uses.map((n, i) => n - (last?.totals.uses[i] ?? 0));
        if (added.some(n => n > 0)) {
            const keep = last ? KEPT_PER_SECOND ** (seconds - last.seconds) : 0;
            this.uses = added.map((n, i) => n + keep * (this.uses[i] ?? 0));
            this.vramUses = totals.vram_uses.map((n, i) =>
                n - (last?.totals.vram_uses[i] ?? 0) + keep * (this.vramUses[i] ?? 0));
        }
        this.samples.push({ seconds, totals });
        // (by time, not number: the engine also sends a status when a request or command starts or ends)
        while (this.samples.length > 2 && this.samples[1].seconds <= seconds - 1)
            this.samples.shift();
    }

    /** Gets the map, or null if the engine reports no uses (a model without experts, say). */
    getMap(): ExpertMap | null {
        const first = this.samples[0], last = this.samples.at(-1);
        if (!last)
            return null;
        const seconds = last.seconds - first.seconds, all = sum(this.uses);
        return {
            experts: last.totals.experts,
            rates: last.totals.uses.map((n, i) => seconds > 0 ? round((n - first.totals.uses[i]) / seconds, 1) : 0),
            vramShares: last.totals.uses.map((_, i) =>
                this.uses[i] > 0 ? round(this.vramUses[i] / this.uses[i], 3) : null),
            vramShare: all > 0 ? sum(this.vramUses) / all : null,
        };
    }
}

/** The part of the uses that still counts for the VRAM shares after another second of writing. */
const KEPT_PER_SECOND = 0.85;

function sum(values: readonly number[]) {
    return values.reduce((a, b) => a + b, 0);
}

function round(n: number, digits: number) {
    return Number(n.toFixed(digits));
}
