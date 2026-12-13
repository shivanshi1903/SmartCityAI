import React, { useEffect, useRef, useState } from "react";
import maplibregl from "maplibre-gl";
import { MapPin } from "lucide-react";
import { api } from "../api/client";
import { ProvenanceBadge } from "../components/StatusBadges";

export const ZoneIntelligencePage: React.FC = () => {
  const [zones, setZones] = useState<any[]>([]);
  const [selectedZone, setSelectedZone] = useState<any>(null);
  const mapContainerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<maplibregl.Map | null>(null);

  useEffect(() => {
    api.zones().then((res) => {
      const z = res.zones || [];
      setZones(z);
      if (z.length) setSelectedZone(z[0]);
    });
  }, []);

  useEffect(() => {
    if (!mapContainerRef.current || zones.length === 0) return;

    const map = new maplibregl.Map({
      container: mapContainerRef.current,
      style: {
        version: 8,
        sources: {
          osm: {
            type: "raster",
            tiles: ["https://tile.openstreetmap.org/{z}/{x}/{y}.png"],
            tileSize: 256,
            attribution: "© OpenStreetMap contributors",
          },
        },
        layers: [{ id: "osm-tiles", type: "raster", source: "osm", paint: { "raster-brightness-max": 0.45, "raster-saturation": -0.6 } }],
      },
      center: [zones[0].longitude || 29.0, zones[0].latitude || 41.0],
      zoom: 2.2,
    });

    zones.forEach((z) => {
      if (z.latitude == null || z.longitude == null) return;
      const el = document.createElement("div");
      el.className = "w-4 h-4 rounded-full bg-cyan-400 border-2 border-white shadow-lg shadow-cyan-400/50 cursor-pointer";
      el.title = z.zone_name;
      el.onclick = () => {
        setSelectedZone(z);
        map.flyTo({ center: [z.longitude, z.latitude], zoom: 9 });
      };
      new maplibregl.Marker({ element: el })
        .setLngLat([z.longitude, z.latitude])
        .setPopup(new maplibregl.Popup({ offset: 14 }).setHTML(`<div style="color:#0f172a;font-size:12px"><b>${z.zone_code}</b><br/>${z.city}<br/>${z.predicted_condition || ""}</div>`))
        .addTo(map);
    });

    mapRef.current = map;
    return () => {
      map.remove();
    };
  }, [zones]);

  const focusZone = (z: any) => {
    setSelectedZone(z);
    if (mapRef.current && z.longitude != null && z.latitude != null) {
      mapRef.current.flyTo({ center: [z.longitude, z.latitude], zoom: 10 });
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white">Zone Intelligence</h1>
          <p className="text-sm text-slate-400">
            Geospatial &amp; sensor-zone metrics extracted dynamically from dataset sensor coordinates and active ML predictions.
          </p>
        </div>
        <ProvenanceBadge label="Dataset Zone Coordinates + ML Predictions" />
      </div>

      <div className="grid lg:grid-cols-12 gap-6">
        <div className="lg:col-span-7 glass-panel rounded-2xl overflow-hidden min-h-[380px] relative">
          <div ref={mapContainerRef} className="w-full h-[380px]" />
        </div>

        <div className="lg:col-span-5 glass-panel rounded-2xl p-6 space-y-4">
          <div className="flex items-center gap-2">
            <MapPin className="w-5 h-5 text-cyan-400" />
            <h2 className="font-semibold text-white">Selected Zone Telemetry</h2>
          </div>
          {selectedZone ? (
            <div className="space-y-3 text-xs">
              <div className="p-3.5 rounded-xl bg-navy-900 border border-blue-500/20">
                <div className="font-mono text-cyan-300 font-bold text-sm">{selectedZone.zone_code}</div>
                <div className="text-slate-300 mt-0.5">{selectedZone.zone_name}</div>
                <div className="text-slate-400 mt-1">
                  Lat/Lon: {selectedZone.latitude}, {selectedZone.longitude} · <ProvenanceBadge label={selectedZone.data_label} />
                </div>
              </div>
              <div className="grid grid-cols-2 gap-3">
                <div className="p-3 rounded-lg bg-navy-950 border border-blue-500/15">
                  <div className="text-slate-400">Traffic</div>
                  <div className="text-base font-mono font-bold text-white">{selectedZone.latest_traffic ?? "N/A"}</div>
                </div>
                <div className="p-3 rounded-lg bg-navy-950 border border-blue-500/15">
                  <div className="text-slate-400">AQI</div>
                  <div className="text-base font-mono font-bold text-white">{selectedZone.latest_aqi ?? "N/A"}</div>
                </div>
                <div className="p-3 rounded-lg bg-navy-950 border border-blue-500/15">
                  <div className="text-slate-400">Energy (kWh)</div>
                  <div className="text-base font-mono font-bold text-white">{selectedZone.latest_energy_kwh ?? "N/A"}</div>
                </div>
                <div className="p-3 rounded-lg bg-navy-950 border border-blue-500/15">
                  <div className="text-slate-400">Anomalies</div>
                  <div className="text-base font-mono font-bold text-amber-300">{selectedZone.anomaly_count}</div>
                </div>
              </div>
              <div className="p-3 rounded-lg bg-navy-900 text-slate-200">
                Condition: <span className="font-semibold text-cyan-300">{selectedZone.predicted_condition}</span>
              </div>
            </div>
          ) : (
            <div className="text-xs text-slate-400">Select a zone from the map or table.</div>
          )}
        </div>
      </div>

      <div className="glass-panel rounded-2xl p-6 overflow-x-auto">
        <table className="w-full text-xs text-left">
          <thead className="text-slate-400 border-b border-blue-500/20">
            <tr>
              <th className="py-2 pr-4">Zone</th>
              <th className="py-2 pr-4">City</th>
              <th className="py-2 pr-4">Traffic</th>
              <th className="py-2 pr-4">AQI</th>
              <th className="py-2 pr-4">Energy (kWh)</th>
              <th className="py-2 pr-4">Anomaly Count</th>
              <th className="py-2 pr-4">Predicted Condition</th>
              <th className="py-2 pr-4">Provenance</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-blue-500/10">
            {zones.map((z) => (
              <tr
                key={z.zone_code}
                onClick={() => focusZone(z)}
                className="cursor-pointer hover:bg-blue-500/10 transition-colors"
              >
                <td className="py-2.5 pr-4 font-mono text-cyan-300 font-semibold">{z.zone_code}</td>
                <td className="py-2.5 pr-4 text-slate-200">{z.city}</td>
                <td className="py-2.5 pr-4 font-mono text-slate-300">{z.latest_traffic ?? "-"}</td>
                <td className="py-2.5 pr-4 font-mono text-slate-300">{z.latest_aqi ?? "-"}</td>
                <td className="py-2.5 pr-4 font-mono text-slate-300">{z.latest_energy_kwh ?? "-"}</td>
                <td className="py-2.5 pr-4 font-mono text-amber-300">{z.anomaly_count}</td>
                <td className="py-2.5 pr-4 text-slate-200">{z.predicted_condition}</td>
                <td className="py-2.5 pr-4"><ProvenanceBadge label={z.data_label} /></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
};
