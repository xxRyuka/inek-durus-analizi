"""İnek duruş analizi için çevrimdışı masaüstü arayüzü."""

import os
import queue
import threading
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2

from inek_durus import AnalysisCancelled, LABELS, analyze_image, analyze_video, read_preview


ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "outputs/model.xml"
VIDEO_TYPES = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
BG = "#0D1823"
PANEL = "#162636"
CANVAS = "#0A121A"
LINE = "#2C4254"
TEXT = "#F0F6FA"
MUTED = "#A9C0CF"
MINT = "#72E0B4"
BLUE = "#8DC6FF"
RED = "#FFC3B4"


class Application:
    def __init__(self, window):
        self.window = window
        self.source = None
        self.output = None
        self.frame = None
        self.result_frame = None
        self.roi = None
        self.anchor = None
        self.hover = None
        self.canvas_map = None
        self.image = None
        self.jobs = queue.Queue()
        self.cancel = threading.Event()
        self.busy = False
        self.closing = False

        window.title("İnek Duruş Analizi")
        window.configure(bg=BG)
        window.minsize(960, 660)
        window.geometry("1100x730")
        window.protocol("WM_DELETE_WINDOW", self.close)
        self.build()
        self.window.after(60, self.poll)
        self.window.after_idle(lambda: self.load(ROOT / "examples/ayakta.mp4"))
        self.window.after_idle(self.window.deiconify)

    @staticmethod
    def label(parent, text, size=11, foreground=TEXT, background=PANEL, bold=False, **options):
        font = ("Segoe UI", size, "bold" if bold else "normal")
        return tk.Label(parent, text=text, fg=foreground, bg=background, font=font, **options)

    @staticmethod
    def button(parent, text, action, primary=False):
        return tk.Button(
            parent, text=text, command=action, font=("Segoe UI", 10, "bold"),
            anchor="center", bg=MINT if primary else LINE, fg=BG if primary else TEXT,
            activebackground="#9BEACA" if primary else "#405C71",
            activeforeground=BG if primary else TEXT, disabledforeground="#78909D",
            relief="flat", borderwidth=0, padx=12, pady=10, cursor="hand2",
            highlightthickness=1, highlightbackground=PANEL, highlightcolor=BLUE,
        )

    def build(self):
        header = tk.Frame(self.window, bg=BG)
        header.pack(fill="x", padx=26, pady=(22, 18))
        heading = tk.Frame(header, bg=BG)
        heading.pack(side="left")
        self.label(heading, "İnek Duruş Analizi", 25, background=BG, bold=True).pack(anchor="w")
        self.label(heading, "Tek inek  ·  Fotoğraf ve video  ·  Çevrimdışı", 11, MUTED, BG).pack(anchor="w", pady=(4, 0))
        self.button(header, "Veri kaynakları", self.show_sources).pack(side="right", anchor="n")

        workspace = tk.Frame(self.window, bg=BG)
        workspace.pack(fill="both", expand=True, padx=26, pady=(0, 23))
        workspace.columnconfigure(1, weight=1)
        workspace.rowconfigure(0, weight=1)
        sidebar = tk.Frame(workspace, bg=PANEL, padx=17, pady=16, width=282)
        sidebar.grid(row=0, column=0, sticky="ns", padx=(0, 15))
        sidebar.pack_propagate(False)

        self.label(sidebar, "Medya", 14, bold=True).pack(anchor="w", pady=(0, 9))
        self.pick_button = self.button(sidebar, "Dosya seç", self.pick)
        self.pick_button.pack(fill="x")
        self.name_label = self.label(sidebar, "Dosya seçilmedi", 10, MUTED, wraplength=240, justify="left")
        self.name_label.pack(anchor="w", pady=(8, 13))
        demo = tk.Frame(sidebar, bg=PANEL)
        demo.pack(fill="x")
        self.lying_demo = self.button(demo, "Yatıyor örneği", lambda: self.load(ROOT / "examples/yatiyor.mp4"))
        self.stand_demo = self.button(demo, "Ayakta örneği", lambda: self.load(ROOT / "examples/ayakta.mp4"))
        self.lying_demo.pack(side="left", fill="x", expand=True, padx=(0, 3))
        self.stand_demo.pack(side="left", fill="x", expand=True, padx=(3, 0))
        tk.Frame(sidebar, bg=LINE, height=1).pack(fill="x", pady=17)

        self.label(sidebar, "Analiz bölgesi", 14, bold=True).pack(anchor="w")
        self.label(
            sidebar, "İneğin tamamını kapsayan alanı önizleme üzerinden sürükleyerek seç.",
            10, MUTED, wraplength=238, justify="left",
        ).pack(anchor="w", pady=(6, 8))
        self.region_label = self.label(sidebar, "Tam kare", 10, BLUE, bold=True)
        self.region_label.pack(anchor="w", pady=(0, 8))
        self.reset_button = self.button(sidebar, "Tam kareyi kullan", self.reset_roi)
        self.reset_button.pack(fill="x")

        action_area = tk.Frame(sidebar, bg=PANEL)
        action_area.pack(side="bottom", fill="x")
        self.analyze_button = self.button(action_area, "Analiz et ve kaydet", self.start, primary=True)
        self.analyze_button.pack(fill="x")
        self.cancel_button = self.button(action_area, "Analizi durdur", self.request_cancel)
        self.cancel_button.pack(fill="x", pady=(7, 0))

        stage = tk.Frame(workspace, bg=PANEL, padx=15, pady=14)
        stage.grid(row=0, column=1, sticky="nsew")
        top = tk.Frame(stage, bg=PANEL)
        top.pack(fill="x", pady=(0, 9))
        self.label(top, "Önizleme", 14, bold=True).pack(side="left")
        self.frame_info = self.label(top, "", 10, MUTED)
        self.frame_info.pack(side="right")
        self.canvas = tk.Canvas(stage, bg=CANVAS, highlightthickness=0, cursor="crosshair")
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda _event: self.render())
        self.canvas.bind("<ButtonPress-1>", self.begin_roi)
        self.canvas.bind("<B1-Motion>", self.move_roi)
        self.canvas.bind("<ButtonRelease-1>", self.end_roi)

        style = ttk.Style(stage)
        style.theme_use("clam")
        style.configure("Posture.Horizontal.TProgressbar", troughcolor=BG, background=MINT,
                        bordercolor=BG, lightcolor=MINT, darkcolor=MINT, thickness=5)
        self.progress = ttk.Progressbar(stage, style="Posture.Horizontal.TProgressbar", maximum=100)
        self.progress.pack(fill="x", pady=(10, 4))
        self.status = self.label(stage, "Bir fotoğraf veya video aç.", 10, MUTED, anchor="w")
        self.status.pack(fill="x", pady=(0, 9))

        result = tk.Frame(stage, bg=PANEL)
        result.pack(fill="x")
        self.summary = []
        for title, color in zip(LABELS, (BLUE, MINT)):
            card = tk.Frame(result, bg=BG, padx=12, pady=7)
            card.pack(side="left", fill="x", expand=True, padx=(0, 6))
            self.label(card, title, 10, color, BG, bold=True).pack(anchor="w")
            value = self.label(card, "—", 16, background=BG, bold=True)
            value.pack(anchor="w")
            self.summary.append(value)
        self.open_button = self.button(result, "Çıktıyı aç", self.open_output)
        self.open_button.pack(side="right", padx=(5, 0))
        self.update_buttons()

    def update_buttons(self):
        for button in (self.pick_button, self.lying_demo, self.stand_demo):
            button.configure(state="disabled" if self.busy else "normal")
        self.reset_button.configure(state="normal" if self.roi is not None and not self.busy else "disabled")
        self.analyze_button.configure(state="normal" if self.source and not self.busy else "disabled")
        self.cancel_button.configure(state="normal" if self.busy and not self.cancel.is_set() else "disabled")
        self.open_button.configure(state="normal" if self.output and not self.busy else "disabled")

    def report(self, text, color=MUTED):
        self.status.configure(text=text, fg=color)

    def pick(self):
        location = filedialog.askopenfilename(
            parent=self.window, title="Fotoğraf veya video seç",
            filetypes=[("Fotoğraf ve video", "*.jpg *.jpeg *.png *.bmp *.webp *.mp4 *.mov *.avi *.mkv *.webm"),
                       ("Tüm dosyalar", "*.*")],
        )
        if location:
            self.load(Path(location))

    def show_sources(self):
        messagebox.showinfo(
            "Veri kaynakları",
            "Eğitim: Nilmini Pusweli, HAMK. CC BY 4.0.\nhttps://doi.org/10.5281/zenodo.20426189\n\n"
            "Örnek klipler: Huimin Liu, CattleBehaviours6. CC BY 4.0.\nhttps://doi.org/10.5281/zenodo.23064957",
            parent=self.window,
        )

    def load(self, path):
        if self.busy:
            return
        try:
            self.frame = read_preview(path, path.suffix.lower() in VIDEO_TYPES)
        except (OSError, ValueError, cv2.error) as error:
            self.report(str(error), RED)
            return
        self.source = path
        self.name_label.configure(text=path.name)
        height, width = self.frame.shape[:2]
        media_type = "Video" if path.suffix.lower() in VIDEO_TYPES else "Fotoğraf"
        self.frame_info.configure(text=f"{media_type}  ·  {width} × {height}")
        self.reset_roi()

    def clear_result(self):
        self.output = None
        self.result_frame = None
        self.progress.configure(value=0)
        for value in self.summary:
            value.configure(text="—")

    def reset_roi(self):
        self.roi = self.anchor = self.hover = None
        self.region_label.configure(text="Tam kare")
        self.clear_result()
        self.report("İnek kadrajı dolduruyorsa tam kareyle analiz edebilirsin.")
        self.render()
        self.update_buttons()

    def render(self):
        canvas = self.canvas
        canvas.delete("all")
        width, height = max(1, canvas.winfo_width()), max(1, canvas.winfo_height())
        if self.frame is None:
            canvas.create_text(width / 2, height / 2, text="Bir fotoğraf veya video seç", fill=MUTED,
                               font=("Segoe UI", 13))
            return
        source = self.result_frame if self.result_frame is not None else self.frame
        h, w = source.shape[:2]
        scale = min(width / w, height / h)
        dw, dh = max(1, round(w * scale)), max(1, round(h * scale))
        left, top = (width - dw) // 2, (height - dh) // 2
        self.canvas_map = (left, top, dw, dh, w, h)
        interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        thumbnail = cv2.resize(source, (dw, dh), interpolation=interpolation)
        self.image = tk.PhotoImage(data=cv2.imencode(".ppm", thumbnail)[1].tobytes(), format="PPM")
        canvas.create_image(left, top, image=self.image, anchor="nw")
        self.draw_selection()

    def draw_selection(self):
        self.canvas.delete("selection")
        if self.result_frame is not None or not self.canvas_map:
            return
        if self.anchor is not None and self.hover is not None:
            x1, y1 = self.anchor
            x2, y2 = self.hover
        elif self.roi is not None:
            x1, y1, width, height = self.roi
            x2, y2 = x1 + width, y1 + height
        else:
            return
        x, y, dw, dh, w, h = self.canvas_map
        self.canvas.create_rectangle(x+x1*dw/w, y+y1*dh/h, x+x2*dw/w, y+y2*dh/h,
                                     outline=BLUE, width=2, tags="selection")

    def source_point(self, event):
        x, y, dw, dh, w, h = self.canvas_map
        return (max(0, min(w, round((event.x-x) * w/dw))),
                max(0, min(h, round((event.y-y) * h/dh))))

    def begin_roi(self, event):
        if self.busy or not self.canvas_map:
            return
        self.clear_result()
        self.anchor = self.hover = self.source_point(event)
        self.render()
        self.update_buttons()

    def move_roi(self, event):
        if self.anchor is not None:
            self.hover = self.source_point(event)
            self.draw_selection()

    def end_roi(self, event):
        if self.anchor is None:
            return
        x1, y1 = self.anchor
        x2, y2 = self.source_point(event)
        self.anchor = self.hover = None
        width, height = abs(x2-x1), abs(y2-y1)
        if min(width, height) >= 8:
            self.roi = (min(x1, x2), min(y1, y2), width, height)
            self.region_label.configure(text=f"Özel bölge  ·  {width} × {height} piksel")
            self.report("Bölge seçildi. Analizi başlatabilirsin.")
        self.draw_selection()
        self.update_buttons()

    def start(self):
        if self.busy or not self.source:
            return
        video = self.source.suffix.lower() in VIDEO_TYPES
        extension = ".mp4" if video else ".png"
        location = filedialog.asksaveasfilename(
            parent=self.window, title="Sonucu kaydet", defaultextension=extension,
            initialfile=f"{self.source.stem}_sonuc{extension}",
            filetypes=[("MP4 video", "*.mp4")] if video else [("PNG görüntü", "*.png")],
        )
        if not location:
            return
        target = Path(location)
        if target.resolve() == self.source.resolve() or target.suffix.lower() != extension:
            self.report(f"Girdi dosyasından farklı bir {extension} çıktı seç.", RED)
            return
        self.clear_result()
        self.busy = True
        self.cancel.clear()
        self.update_buttons()
        self.report("Analiz çalışıyor…", BLUE)
        threading.Thread(target=self.run_job, args=(self.source, target, self.frame, self.roi, video),
                         daemon=True).start()

    def run_job(self, source, target, frame, roi, video):
        try:
            if video:
                counts = analyze_video(MODEL, source, target, roi, on_progress=self.progress_update,
                                       is_cancelled=self.cancel.is_set)
                annotated = read_preview(target, True)
            else:
                label, annotated = analyze_image(MODEL, frame, roi)
                if self.cancel.is_set():
                    raise AnalysisCancelled()
                encoded, image = cv2.imencode(".png", annotated)
                if not encoded:
                    raise ValueError("PNG çıktısı oluşturulamadı.")
                target.write_bytes(image.tobytes())
                counts = [int(label == i) for i in range(len(LABELS))]
            self.jobs.put(("done", (target, annotated, counts, video)))
        except AnalysisCancelled:
            self.jobs.put(("stopped", None))
        except (OSError, ValueError, cv2.error) as error:
            self.jobs.put(("error", str(error)))

    def progress_update(self, done, total):
        self.jobs.put(("progress", (done, total)))

    def poll(self):
        while not self.jobs.empty():
            kind, value = self.jobs.get_nowait()
            if kind == "progress":
                done, total = value
                if total:
                    self.progress.configure(value=min(done / total * 100, 100))
                if not self.cancel.is_set():
                    self.report(f"{done} kare işlendi…", BLUE)
                continue
            self.busy = False
            if kind == "done":
                self.output, self.result_frame, counts, video = value
                self.progress.configure(value=100)
                for label, count in zip(self.summary, counts):
                    label.configure(text=f"{count} kare" if video else ("✓" if count else "—"))
                status = f"{sum(counts)} kare işlendi" if video else LABELS[counts.index(1)]
                self.report(f"{status}  ·  {self.output.name} kaydedildi", MINT)
                self.render()
            elif kind == "stopped":
                self.report("Analiz durduruldu.")
                self.progress.configure(value=0)
            else:
                self.report(f"Analiz tamamlanamadı. {value}", RED)
            self.update_buttons()
        if self.closing and not self.busy:
            self.window.destroy()
        else:
            self.window.after(60, self.poll)

    def request_cancel(self):
        self.cancel.set()
        self.report("Analiz durduruluyor…")
        self.update_buttons()

    def open_output(self):
        if self.output:
            try:
                if os.name == "nt":
                    os.startfile(self.output)
                else:
                    webbrowser.open(self.output.resolve().as_uri())
            except OSError as error:
                self.report(str(error), RED)

    def close(self):
        if self.busy:
            self.closing = True
            self.request_cancel()
        else:
            self.window.destroy()


def main():
    window = tk.Tk()
    Application(window)
    window.mainloop()


if __name__ == "__main__":
    main()
