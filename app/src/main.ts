import './engine/engine.css';
import './app/app.css';
import { mountApp } from './app/app';

mountApp(document.querySelector<HTMLDivElement>('#app')!);
