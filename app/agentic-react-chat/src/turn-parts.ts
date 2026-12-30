import type { ChatTurn, TurnPart } from './types.js';

/** Gets the parts of `turn` in the order they happened, or in a likely order if it was recorded
 *  without them. */
export function getTurnParts(turn: ChatTurn): TurnPart[] {
    return turn.parts ?? getLegacyParts(turn);
}

/** The parts of a turn saved before turns recorded their order. */
function getLegacyParts(turn: ChatTurn): TurnPart[] {
    const parts: TurnPart[] = [];
    if (turn.reasoning) {
        parts.push({ kind: 'reasoning', start: 0, end: turn.reasoning.length });
    }
    for (const kind of ['toolCalls', 'questions', 'htmlLinks', 'inlineHtml'] as const) {
        turn[kind]?.forEach((_, index) => parts.push({ kind, index }));
    }
    if (turn.content) {
        parts.push({ kind: 'content', start: 0, end: turn.content.length });
    }
    return parts;
}
