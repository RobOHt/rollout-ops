import { useState } from 'react';
import { Header, type ActiveTab } from './components/Header';
import { FleetControlView } from './components/FleetControlView';
import { EvalGateView } from './components/EvalGateView';
import { LifecycleReproView } from './components/LifecycleReproView';

export function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>('fleet');

  return (
    <div className="app-shell">
      <Header activeTab={activeTab} onSelectTab={setActiveTab} />
      <main className="main-container">
        {activeTab === 'fleet' && <FleetControlView />}
        {activeTab === 'eval' && <EvalGateView />}
        {activeTab === 'lifecycle' && <LifecycleReproView />}
      </main>
      <footer className="footer">
        <div className="footer-inner">
          <span>
            Rollout Ops — Independent World-Model MLOps Control Plane &amp; CI Eval Workbench by{' '}
            <a href="https://github.com/RobOHt" target="_blank" rel="noopener noreferrer">
              Robin Zhong
            </a>
          </span>
          <span className="mono">
            Deterministic Python CLI + TypeScript Engine · Verified by pytest &amp; Vitest
          </span>
        </div>
      </footer>
    </div>
  );
}
