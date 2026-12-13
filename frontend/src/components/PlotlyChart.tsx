import React, { useEffect, useRef } from "react";
import Plotly from "plotly.js-dist-min";

interface PlotlyChartProps {
  data: any[];
  layout?: Record<string, any>;
  className?: string;
  height?: number;
}

export const PlotlyChart: React.FC<PlotlyChartProps> = ({
  data,
  layout = {},
  className = "",
  height = 320,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const mergedLayout = {
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(8,16,36,0.55)",
      font: { color: "#cbd5e1", family: "Inter, sans-serif", size: 11 },
      margin: { t: 28, r: 20, b: 42, l: 48 },
      height,
      xaxis: { gridcolor: "rgba(59,130,246,0.12)", zerolinecolor: "rgba(59,130,246,0.2)" },
      yaxis: { gridcolor: "rgba(59,130,246,0.12)", zerolinecolor: "rgba(59,130,246,0.2)" },
      ...layout,
    };
    Plotly.newPlot(el, data, mergedLayout, { responsive: true, displayModeBar: false });
    return () => {
      Plotly.purge(el);
    };
  }, [data, layout, height]);

  return <div ref={containerRef} className={`w-full ${className}`} style={{ minHeight: height }} />;
};
