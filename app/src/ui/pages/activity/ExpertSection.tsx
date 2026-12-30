import { useMemo, useState } from 'react';

import { type ExpertMap } from '../../../base/engine-types.ts';
import { formatInt, formatNumber } from '../../../base/format.ts';
import { HexMap } from '../../common/HexMap.tsx';
import { FlexColumn, FlexRow, Section } from '../../common/layout.tsx';
import { callApi, usePolling } from '../../data/server.ts';
import { t } from '../../i18n.ts';

/** The Activity page's map of the model's experts, which glow as the model uses them, and how many of the uses VRAM
 *  served. Shows nothing for a model without experts or an engine that does not count their uses. */
export function ExpertSection() {
    const [map, setMap] = useState<ExpertMap | null>(null);
    usePolling(async isCurrent => {
        const answer = await callApi<ExpertMap | null>('GET', '/api/expert-map').catch(() => null);
        if (isCurrent())
            setMap(answer);
    }, 500, []);
    const outlined = useMemo(() => map?.vramShares.map(share => share != null && share < FILLED_FROM) ?? [], [map]);
    if (!map)
        return null;
    return (
        <Section title={t('Experts')} info={describeMap(map)}>
            <FlexRow gap={24} wrap>
                <FlexColumn gap={12} className="expert-shares">
                    <Share label={t('From VRAM')} value={map.vramShare}/>
                    <Share label={t('From RAM or SSD')} value={map.vramShare == null ? null : 1 - map.vramShare}
                        isOutlined/>
                </FlexColumn>
                <HexMap rates={map.rates} outlined={outlined} label={t('Which experts the model uses now')}/>
            </FlexRow>
        </Section>);
}

/** The least share of a cell's uses that VRAM served for the cell to be drawn filled. */
const FILLED_FROM = 0.75;

/** A share of the recent uses, with the kind of cell it stands for. */
function Share(p: { label: string; value: number | null; isOutlined?: boolean }) {
    return (
        <div>
            <FlexRow align="center" gap={6} className="muted small">
                <svg viewBox="-9 -9 18 18" width="13" height="13" aria-hidden>
                    <path d="M0-8 7-4V4L0 8-7 4V-4Z" fill={p.isOutlined ? 'none' : 'currentColor'}
                        stroke="currentColor" strokeWidth="2"/>
                </svg>{p.label}
            </FlexRow>
            <div className="card-value">{p.value == null ? '–' : `${formatNumber(100 * p.value, 1)}%`}</div>
        </div>);
}

function describeMap(map: ExpertMap) {
    return <>
        <p>{t('An expert is a small part of the model that only some tokens use. Each hexagon is a group of about {n} '
            + 'of this model\'s {total} experts, in the order of its layers from the top left.',
            { n: formatInt(Math.max(1, Math.round(map.experts / map.rates.length))), total: formatInt(map.experts) },
            'monitor.expert-map-help')}</p>
        <p>{t('The glow is measured: the more often the model used a group in the last second of writing, compared '
            + 'with the other groups, the brighter it is. The single flashes come at random moments, more often in '
            + 'busier groups, as the real uses are too many to show. Reading prompts is not counted.',
            'monitor.expert-glow-help')}</p>
        <p>{t('The percentages say where the experts were as the model lately used them. A hexagon is an outline when '
            + 'more than a quarter of its uses were of experts outside VRAM, which take longer.',
            'monitor.expert-shares-help')}</p>
    </>;
}
