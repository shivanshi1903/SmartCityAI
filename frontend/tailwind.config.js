/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        navy: {
          950: "#040814",
          900: "#081024",
          850: "#0c1733",
          800: "#112042",
        },
        electric: "#2563eb",
        cyanpulse: "#06b6d4",
        indigoglow: "#6366f1",
        urbangreen: "#10b981",
      },
      fontFamily: {
        sans: ["Inter", "system-ui", "-apple-system", "sans-serif"],
        mono: ["JetBrains Mono", "ui-monospace", "SFMono-Regular", "monospace"],
      },
    },
  },
  plugins: [],
};
