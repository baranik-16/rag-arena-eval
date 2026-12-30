import React from 'react';
import { useQuery } from '@tanstack/react-query';
import { api } from '../lib/api';
import { FigureFrame, Sidenote, Skeleton } from '../components/schematic/SchematicPrimitives';

export const AboutScreen: React.FC = () => {
  const { data: info, isLoading } = useQuery({ queryKey: ['metricsInfo'], queryFn: api.metricsInfo });
  const metrics = (info?.metrics as Array<Record<string, string>> | undefined) ?? [];
  const citations = (info?.citations as Array<Record<string, string | number>> | undefined) ?? [];

  return (
    <div className="space-y-5 pb-10">
      <header className="border-b border-[var(--rule-strong)] pb-4">
        <p className="font-mono-tech text-[11px] uppercase tracking-wider text-[var(--ink-3)]">
          Protocol · Parity · Licences · References
        </p>
        <h1 className="mt-1 font-display text-2xl font-bold tracking-tight md:text-3xl">Methodology & References</h1>
      </header>

      <FigureFrame
        figNumber="FIG. 10"
        title="Metric Definitions & Citations"
        caption="All metrics are implemented from scratch and validated to <= 5.55e-17 against ranx==0.3.21."
        sidenote={
          <Sidenote index="1" title="Licence Rule">
            Committed demo-pack text is limited to HotpotQA (CC BY-SA 4.0) and Qasper (CC BY 4.0).
          </Sidenote>
        }
      >
        {isLoading ? (
          <Skeleton className="h-64 w-full" />
        ) : (
          <div className="space-y-4 text-xs">
            <div className="grid gap-2 md:grid-cols-2">
              {metrics.map((m) => (
                <div key={m.id} className="border border-[var(--rule)] bg-[var(--bg-well)] p-3">
                  <div className="font-semibold text-[var(--ink-1)]">{m.name}</div>
                  <div className="mt-1 font-mono-tech text-[11px] text-[var(--pen-dense)]">{m.formula}</div>
                  <p className="mt-1 text-[var(--ink-2)]">{m.plain}</p>
                </div>
              ))}
            </div>
            <ol className="list-decimal space-y-1 pl-5 text-[var(--ink-2)]">
              {citations.map((c) => (
                <li key={String(c.key)}>
                  <strong>{String(c.authors)} ({String(c.year)})</strong>. {String(c.title)}. {String(c.venue)}.
                </li>
              ))}
            </ol>
          </div>
        )}
      </FigureFrame>
    </div>
  );
};
