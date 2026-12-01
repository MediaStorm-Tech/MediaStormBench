import { detectChart } from "./detect.js";
import { fitChart } from "./fit.js";

self.onmessage = ({ data }) => {
  try {
    const chart = detectChart(data);
    self.postMessage(
      chart
        ? { ...fitChart(chart.samples), points: chart.points }
        : { status: "no-chart", ranked: [] },
    );
  } catch {
    self.postMessage({ status: "error", ranked: [] });
  }
};
