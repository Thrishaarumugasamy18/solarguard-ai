/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        solar: { 50: "#eef7f2", 100: "#d5ece0", 200: "#abd8c1", 500: "#2f8f62", 600: "#25784f", 700: "#1f6f4a", 800: "#175a3c", 900: "#10422c" },
        navy: { 50: "#f1f4f8", 100: "#e1e7ef", 200: "#c3cedd", 400: "#6d82a1", 600: "#2c4468", 800: "#17304f", 900: "#12263f", 950: "#0b1829" },
        teal2: { 50: "#e9f7f7", 100: "#c8ecec", 500: "#1a9aa0", 600: "#147e84", 700: "#10666b" },
        paper: "#f7f9fb",
      },
      fontFamily: { sans: ["Manrope", "Segoe UI", "system-ui", "sans-serif"] },
      boxShadow: { card: "0 1px 2px rgba(18,38,63,.05), 0 4px 14px rgba(18,38,63,.04)" },
    },
  },
  plugins: [],
};
