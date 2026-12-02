import { create } from "zustand";
import { persist } from "zustand/middleware";
import type { Message, PredictionResponse } from "./api";

type View = "overview" | "forecast" | "assistant";

type State = {
  theme: "light" | "dark";
  view: View;
  thread: string;
  messages: Message[];
  latest: PredictionResponse | null;
  setView: (view: View) => void;
  toggleTheme: () => void;
  addMessage: (message: Message) => void;
  setLatest: (prediction: PredictionResponse) => void;
};

const initial =
  typeof document !== "undefined" &&
  document.documentElement.classList.contains("dark")
    ? "dark"
    : "light";

export const useStore = create<State>()(
  persist(
    (set, get) => ({
      theme: initial,
      view: "overview",
      thread: crypto.randomUUID(),
      messages: [],
      latest: null,

      setView: (view) => set({ view }),

      toggleTheme: () => {
        const theme = get().theme === "dark" ? "light" : "dark";

        document.documentElement.classList.toggle("dark", theme === "dark");
        set({ theme });
      },

      addMessage: (message) =>
        set((state) => ({
          messages: [...state.messages, message].slice(-40),
        })),

      setLatest: (latest) => set({ latest }),
    }),
    {
      name: "andes-ui",
      partialize: (state) =>
        ({
          theme: state.theme,
          thread: state.thread,
          messages: state.messages,
          latest: state.latest,
        }) as State,
      onRehydrateStorage: () => (state) => {
        if (state) {
          document.documentElement.classList.toggle(
            "dark",
            state.theme === "dark",
          );
        }
      },
    },
  ),
);
