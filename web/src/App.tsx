import React, { useEffect } from 'react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { AppShell } from './components/layout/AppShell';
import { ToastViewport } from './components/ui/Primitives';
import { DesignSystemScreen } from './screens/DesignSystemScreen';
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

  if (screen === 'design') return <DesignSystemScreen />;
  return <DesignSystemScreen />;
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
