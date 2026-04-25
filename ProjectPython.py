import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


PRESETS = {
    "Neutralism (0/0)": {"a12": 0.0, "a21": 0.0},
    "Mutualism (+/+)": {"a12": 0.002, "a21": 0.002},
    "Competition (-/-)": {"a12": -0.002, "a21": -0.002},
    "Commensalism (+/0)": {"a12": 0.002, "a21": 0.0},
    "Amensalism (-/0)": {"a12": -0.002, "a21": 0.0},
    "Predation/Parasitism (-/+)": {"a12": -0.1, "a21": 0.1},
    "Lotka-Volterra": {"a12": -0.1, "a21": 0.1},
}


DEFAULT_BASE = {
    "r1": 1.0,
    "r2": 0.0,
    "r3": -1.0,
    "r4": 0.0,
    "K1": 10.0,
    "K2": 10.0,
}

DEFAULT_Y0 = {"x0": 12.0, "z0": 9.0}
DEFAULT_T = {"t0": 0.0, "t1": 50.0, "n": 5000}


def generalized_two_species(t, y, p):
    x, z = y
    x = max(x, 1e-12)
    z = max(z, 1e-12)

    dx = x * (p["r1"] - (p["r2"] * x / p["K1"])) + p["a12"] * x * z
    dz = z * (p["r3"] - (p["r4"] * z / p["K2"])) + p["a21"] * x * z

    return [dx, dz]


def integrate_system(y0, t_eval, params):
    sol = solve_ivp(
        fun=lambda t, y: generalized_two_species(t, y, params),
        t_span=(t_eval[0], t_eval[-1]),
        y0=y0,
        t_eval=t_eval,
        method="RK45",
        rtol=1e-8,
        atol=1e-10,
        max_step=(t_eval[-1] - t_eval[0]) / len(t_eval),
    )

    Y = sol.y.T
    return np.maximum(Y, 0.0)


class TwoSpeciesApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Two Species Model Simulation")
        self.root.geometry("1200x750")

        self.model_var = tk.StringVar(value="Lotka-Volterra")
        self.manual_var = tk.BooleanVar(value=False)

        self.vars = {
            "r1": tk.DoubleVar(value=DEFAULT_BASE["r1"]),
            "r2": tk.DoubleVar(value=DEFAULT_BASE["r2"]),
            "r3": tk.DoubleVar(value=DEFAULT_BASE["r3"]),
            "r4": tk.DoubleVar(value=DEFAULT_BASE["r4"]),
            "K1": tk.DoubleVar(value=DEFAULT_BASE["K1"]),
            "K2": tk.DoubleVar(value=DEFAULT_BASE["K2"]),
            "a12": tk.DoubleVar(value=PRESETS["Lotka-Volterra"]["a12"]),
            "a21": tk.DoubleVar(value=PRESETS["Lotka-Volterra"]["a21"]),
            "x0": tk.DoubleVar(value=DEFAULT_Y0["x0"]),
            "z0": tk.DoubleVar(value=DEFAULT_Y0["z0"]),
            "t0": tk.DoubleVar(value=DEFAULT_T["t0"]),
            "t1": tk.DoubleVar(value=DEFAULT_T["t1"]),
            "n": tk.IntVar(value=DEFAULT_T["n"]),
        }

        self.create_widgets()
        self.apply_preset()
        self.update_locking()

    def create_widgets(self):
        main_frame = ttk.Frame(self.root, padding=10)
        main_frame.pack(fill=tk.BOTH, expand=True)

        control_frame = ttk.Frame(main_frame)
        control_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))

        graph_frame = ttk.Frame(main_frame)
        graph_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        ttk.Label(control_frame, text="Model Selection", font=("Arial", 11, "bold")).pack(anchor="w")

        model_box = ttk.Combobox(
            control_frame,
            textvariable=self.model_var,
            values=list(PRESETS.keys()),
            state="readonly",
            width=30,
        )
        model_box.pack(anchor="w", pady=5)
        model_box.bind("<<ComboboxSelected>>", lambda e: self.apply_preset())

        ttk.Checkbutton(
            control_frame,
            text="Manual mode",
            variable=self.manual_var,
            command=self.on_manual_toggle,
        ).pack(anchor="w", pady=5)

        ttk.Button(control_frame, text="Run Simulation", command=self.simulate_and_plot).pack(fill=tk.X, pady=5)
        ttk.Button(control_frame, text="Reset", command=self.reset_all).pack(fill=tk.X, pady=5)

        ttk.Separator(control_frame).pack(fill=tk.X, pady=10)

        ttk.Label(control_frame, text="Base Parameters", font=("Arial", 11, "bold")).pack(anchor="w")

        self.add_slider(control_frame, "r1", -2.0, 2.0)
        self.add_slider(control_frame, "r2", -2.0, 2.0)
        self.add_slider(control_frame, "r3", -2.0, 2.0)
        self.add_slider(control_frame, "r4", -2.0, 2.0)

        self.add_entry(control_frame, "K1")
        self.add_entry(control_frame, "K2")

        ttk.Separator(control_frame).pack(fill=tk.X, pady=10)

        ttk.Label(control_frame, text="Interaction Parameters", font=("Arial", 11, "bold")).pack(anchor="w")

        self.a12_entry = self.add_entry(control_frame, "a12")
        self.a21_entry = self.add_entry(control_frame, "a21")

        ttk.Separator(control_frame).pack(fill=tk.X, pady=10)

        ttk.Label(control_frame, text="Initial Conditions", font=("Arial", 11, "bold")).pack(anchor="w")

        self.add_entry(control_frame, "x0")
        self.add_entry(control_frame, "z0")

        ttk.Separator(control_frame).pack(fill=tk.X, pady=10)

        ttk.Label(control_frame, text="Time Settings", font=("Arial", 11, "bold")).pack(anchor="w")

        self.add_entry(control_frame, "t0")
        self.add_entry(control_frame, "t1")
        self.add_entry(control_frame, "n")

        self.fig, self.ax = plt.subplots(1, 2, figsize=(9, 4.5))
        self.canvas = FigureCanvasTkAgg(self.fig, master=graph_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.info_label = ttk.Label(graph_frame, text="", justify=tk.LEFT)
        self.info_label.pack(anchor="w", pady=5)

    def add_entry(self, parent, name):
        frame = ttk.Frame(parent)
        frame.pack(fill=tk.X, pady=2)

        ttk.Label(frame, text=name, width=5).pack(side=tk.LEFT)
        entry = ttk.Entry(frame, textvariable=self.vars[name], width=15)
        entry.pack(side=tk.LEFT)

        return entry

    def add_slider(self, parent, name, min_val, max_val):
        frame = ttk.Frame(parent)
        frame.pack(fill=tk.X, pady=2)

        ttk.Label(frame, text=name, width=5).pack(side=tk.LEFT)

        scale = ttk.Scale(
            frame,
            from_=min_val,
            to=max_val,
            variable=self.vars[name],
            orient=tk.HORIZONTAL,
        )
        scale.pack(side=tk.LEFT, fill=tk.X, expand=True)

        value_label = ttk.Label(frame, textvariable=self.vars[name], width=6)
        value_label.pack(side=tk.LEFT)

    def apply_preset(self):
        model_name = self.model_var.get()

        if model_name == "Lotka-Volterra":
            for key, value in DEFAULT_BASE.items():
                self.vars[key].set(value)

            self.vars["x0"].set(DEFAULT_Y0["x0"])
            self.vars["z0"].set(DEFAULT_Y0["z0"])
            self.vars["t0"].set(DEFAULT_T["t0"])
            self.vars["t1"].set(DEFAULT_T["t1"])
            self.vars["n"].set(DEFAULT_T["n"])

        if not self.manual_var.get():
            self.vars["a12"].set(PRESETS[model_name]["a12"])
            self.vars["a21"].set(PRESETS[model_name]["a21"])

        self.update_locking()

    def update_locking(self):
        state = "normal" if self.manual_var.get() else "disabled"
        self.a12_entry.config(state=state)
        self.a21_entry.config(state=state)

    def on_manual_toggle(self):
        if not self.manual_var.get():
            self.apply_preset()
        self.update_locking()

    def build_params(self):
        return {
            "r1": float(self.vars["r1"].get()),
            "r2": float(self.vars["r2"].get()),
            "r3": float(self.vars["r3"].get()),
            "r4": float(self.vars["r4"].get()),
            "K1": float(self.vars["K1"].get()),
            "K2": float(self.vars["K2"].get()),
            "a12": float(self.vars["a12"].get()),
            "a21": float(self.vars["a21"].get()),
        }

    def build_time(self):
        t0 = float(self.vars["t0"].get())
        t1 = float(self.vars["t1"].get())
        n = int(self.vars["n"].get())

        if n < 2:
            n = 2

        if t1 <= t0:
            t1 = t0 + 1.0

        return np.linspace(t0, t1, n)

    def simulate_and_plot(self):
        try:
            params = self.build_params()
            t = self.build_time()
            y0 = [float(self.vars["x0"].get()), float(self.vars["z0"].get())]

            Y = integrate_system(y0, t, params)
            x, z = Y[:, 0], Y[:, 1]

            for axis in self.ax:
                axis.clear()

            self.ax[0].plot(t, x, label="Species A (x)")
            self.ax[0].plot(t, z, label="Species B (z)")
            self.ax[0].set_title(self.model_var.get())
            self.ax[0].set_xlabel("Time")
            self.ax[0].set_ylabel("Population")
            self.ax[0].grid(True)
            self.ax[0].legend()

            self.ax[1].plot(x, z)
            self.ax[1].set_title("Phase plane (x vs z)")
            self.ax[1].set_xlabel("x")
            self.ax[1].set_ylabel("z")
            self.ax[1].grid(True)

            self.fig.tight_layout()
            self.canvas.draw()

            self.info_label.config(
                text=f"Parameters used: {params}\nInitial conditions: {y0} | Time grid: ({t[0]}, {t[-1]}, {len(t)})"
            )

        except Exception as e:
            messagebox.showerror("Error", str(e))

    def reset_all(self):
        for key, value in DEFAULT_BASE.items():
            self.vars[key].set(value)

        self.vars["x0"].set(DEFAULT_Y0["x0"])
        self.vars["z0"].set(DEFAULT_Y0["z0"])
        self.vars["t0"].set(DEFAULT_T["t0"])
        self.vars["t1"].set(DEFAULT_T["t1"])
        self.vars["n"].set(DEFAULT_T["n"])

        self.manual_var.set(False)
        self.model_var.set("Lotka-Volterra")
        self.apply_preset()
        self.update_locking()


if __name__ == "__main__":
    root = tk.Tk()
    app = TwoSpeciesApp(root)
    root.mainloop()