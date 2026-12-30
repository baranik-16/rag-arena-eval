import React, { useEffect } from 'react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { AppShell } from './components/layout/AppShell';
import { ToastViewport } from './components/ui/Primitives';
import { AboutScreen } from './screens/AboutScreen';
import { ArenaScreen } from './screens/ArenaScreen';
import { ChunkingLabScreen } from './screens/ChunkingLabScreen';
import { DesignSystemScreen } from './screens/DesignSystemScreen';
import { FailureAtlasScreen } from './screens/FailureAtlasScreen';
import { FaithfulnessLabScreen } from './screens/FaithfulnessLabScreen';
import { NotebookScreen } from './screens/NotebookScreen';
import { OverviewScreen } from './screens/OverviewScreen';
import { QueryInspectorScreen } from './screens/QueryInspectorScreen';
import { RouterLabScreen } from './screens/RouterLabScreen';
import { TradeoffsScreen } from './screens/TradeoffsScreen';
import { useArenaStore, type ScreenId } from './store/useArenaStore';

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: 1000 * 60 * 5,
      retry: 1,
    },
  },
});

const ScreenRouter: React.FC = () => {
  const screen = useArenaStore((s) => s.screen);
  const setScreen = useArenaStore((s) => s.setScreen);

  useEffect(() => {
    const onPop = () => {
      const p = window.location.pathname.replace(/^\/+|\/+$/g, '').toLowerCase();
      const valid: ScreenId[] = [
        'overview',
        'arena',
        'inspector',
        'chunking',
        'tradeoffs',
        'router',
        'failures',
        'faithfulness',
        'notebook',
        'about',
        'design',
      ];
      setScreen((valid.includes(p as ScreenId) ? p : 'overview') as ScreenId);
    };
    window.addEventListener('popstate', onPop);
    return () => window.removeEventListener('popstate', onPop);
  }, [setScreen]);

  switch (screen) {
    case 'arena':
      return <ArenaScreen />;
    case 'inspector':
      return <QueryInspectorScreen />;
    case 'chunking':
      return <ChunkingLabScreen />;
    case 'tradeoffs':
      return <TradeoffsScreen />;
    case 'router':
      return <RouterLabScreen />;
    case 'failures':
      return <FailureAtlasScreen />;
    case 'faithfulness':
      return <FaithfulnessLabScreen />;
    case 'notebook':
      return <NotebookScreen />;
    case 'about':
      return <AboutScreen />;
    case 'design':
      return <DesignSystemScreen />;
    case 'overview':
    default:
      return <OverviewScreen />;
  }
};

export const App: React.FC = () => (
  <QueryClientProvider client={queryClient}>
    <AppShell>
      <ScreenRouter />
    </AppShell>
    <ToastViewport />
  </QueryClientProvider>
);

export default App;
