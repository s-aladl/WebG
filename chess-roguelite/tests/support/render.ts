// Loaded through Vite's SSR loader by UI tests so React, the renderer and the
// components share one module graph (separate React copies break hooks).
import { createElement, type ComponentType } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
export { StartScreen } from '../../src/ui/setup/StartScreen'

export function render<P extends object>(component: ComponentType<P>, props: P): string {
  return renderToStaticMarkup(createElement(component, props))
}
