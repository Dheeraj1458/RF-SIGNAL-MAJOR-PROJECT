// Minimal typings for the pre-built, minified Plotly bundle.

declare module "plotly.js-dist-min" {
  type Obj = Record<string, unknown>;

  interface PlotlyStatic {
    react(root: HTMLElement, data: Obj[], layout?: Obj, config?: Obj): Promise<HTMLElement>;
    purge(root: HTMLElement): void;
    Plots: { resize(root: HTMLElement): Promise<void> | void };
  }

  const Plotly: PlotlyStatic;
  export default Plotly;
}
