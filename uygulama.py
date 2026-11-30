"""İnek duruş analizi için çevrimdışı masaüstü arayüzü."""

import os
import queue
import shutil
import tempfile
import threading
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2

from inek_durus import AnalysisCancelled, DISPLAY_LABELS, analyze_image, analyze_video, read_preview
from internet_galerisi import InternetGallery


ROOT = Path(__file__).resolve().parent
PHOTO_MODEL = ROOT / "models/posture.json"
VIDEO_MODEL = ROOT / "models/video-posture.json"
VIDEO_TYPES = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
BG = "#F0F5F2"
PANEL = "#FFFFFF"
CANVAS = "#182E28"
LINE = "#DDE9E3"
TEXT = "#192E27"
MUTED = "#4B6259"
MINT = "#12614D"
BLUE = "#275C8C"
RED = "#9A3527"
AMBER = "#825615"


class Application:
    def __init__(self, window):
        cv2.setNumThreads(4)
        self.window = window
        self.source = None
        self.output = None
        self.frame = None
        self.result_frame = None
        self.roi = None
        self.region_ready = False
        self.expected = None
        self.anchor = None
        self.hover = None
        self.canvas_map = None
        self.image = None
        self.jobs = queue.Queue()
        self.cancel = threading.Event()
        self.busy = False
        self.closing = False
        self.work_dir = tempfile.TemporaryDirectory(prefix='inek-uygulama-', ignore_cleanup_errors=True)
        self.job_number = 0

        window.title("İnek Duruş Analizi")
        window.configure(bg=BG)
        window.minsize(1000, 690)
        window.geometry("1180x790")
        window.protocol("WM_DELETE_WINDOW", self.close)
        self.build()
        self.window.after(60, self.poll)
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
            activebackground="#0B4737" if primary else "#C8DAD0",
            activeforeground=BG if primary else TEXT, disabledforeground="#648078",
            relief="flat", borderwidth=0, padx=12, pady=10, cursor="hand2",
            highlightthickness=1, highlightbackground=PANEL, highlightcolor=BLUE,
        )

    def build(self):
        header = tk.Frame(self.window, bg=BG)
        header.pack(fill="x", padx=24, pady=(16, 12))
        heading = tk.Frame(header, bg=BG)
        heading.pack(side="left")
        self.label(heading, "İnek Duruş Analizi", 25, background=BG, bold=True).pack(anchor="w")
        self.label(heading, "Yatıyor / Ayakta  ·  Fotoğraf ve video", 11, MUTED, BG).pack(anchor="w", pady=(4, 0))
        self.button(header, "Veri kaynakları", self.show_sources).pack(side="right", anchor="n")

        style = ttk.Style(self.window)
        style.theme_use('clam')
        style.configure('TNotebook', background=BG, borderwidth=0)
        style.configure('TNotebook.Tab', padding=(18, 9), font=('Segoe UI', 11, 'bold'))
        style.map('TNotebook.Tab', background=[('selected', PANEL)], foreground=[('selected', MINT)])
        style.configure('Treeview', rowheight=30, font=('Segoe UI', 10), fieldbackground=PANEL)
        style.configure('Treeview.Heading', font=('Segoe UI', 10, 'bold'), background=LINE)
        style.map('Treeview', background=[('selected', '#DFEFE7')], foreground=[('selected', TEXT)])
        self.tabs = ttk.Notebook(self.window)
        self.tabs.pack(fill='both', expand=True, padx=24, pady=(0, 21))
        gallery_page = tk.Frame(self.tabs, bg=BG, padx=10, pady=10)
        analysis_page = tk.Frame(self.tabs, bg=BG, padx=10, pady=10)
        self.tabs.add(gallery_page, text='İnternet testleri')
        self.tabs.add(analysis_page, text='Kendi dosyamı analiz et')
        self.analysis_page = analysis_page
        self.gallery = InternetGallery(gallery_page, ROOT, self.open_gallery_sample)

        workspace = tk.Frame(analysis_page, bg=BG)
        workspace.pack(fill="both", expand=True)
        workspace.columnconfigure(1, weight=1)
        workspace.rowconfigure(0, weight=1)
        sidebar = tk.Frame(workspace, bg=PANEL, padx=17, pady=16, width=282)
        sidebar.grid(row=0, column=0, sticky="ns", padx=(0, 15))
        sidebar.pack_propagate(False)

        self.label(sidebar, "1  Dosyanı aç", 14, bold=True).pack(anchor="w", pady=(0, 9))
        self.pick_button = self.button(sidebar, "Fotoğraf veya video seç", self.pick, primary=True)
        self.pick_button.pack(fill="x")
        self.name_label = self.label(sidebar, "Dosya seçilmedi", 10, MUTED, wraplength=240, justify="left")
        self.name_label.pack(anchor="w", pady=(8, 13))
        tk.Frame(sidebar, bg=LINE, height=1).pack(fill="x", pady=17)

        self.label(sidebar, "2  İneği seç", 14, bold=True).pack(anchor="w")
        self.label(
            sidebar, "Gövde ve ayaklar içeride kalacak şekilde görüntüde bir kutu çiz.",
            10, MUTED, wraplength=238, justify="left",
        ).pack(anchor="w", pady=(6, 8))
        self.region_label = self.label(sidebar, "Alan seçilmedi", 10, BLUE, bold=True)
        self.region_label.pack(anchor="w", pady=(0, 8))
        self.reset_button = self.button(sidebar, "Tam kareyi kullan", self.reset_roi)
        self.reset_button.pack(fill="x")
        self.label(sidebar, "Tam kareyi, görüntüyü tek bir inek dolduruyorsa seç.",
                   9, MUTED, wraplength=232, justify='left').pack(anchor='w', pady=(7, 0))

        action_area = tk.Frame(sidebar, bg=PANEL)
        action_area.pack(side="bottom", fill="x")
        self.analyze_button = self.button(action_area, "3  Analiz et", self.start, primary=True)
        self.analyze_button.pack(fill="x")
        self.cancel_button = self.button(action_area, "Analizi durdur", self.request_cancel)
        self.cancel_button.pack(fill="x", pady=(7, 0))

        stage = tk.Frame(workspace, bg=PANEL, padx=15, pady=14)
        stage.grid(row=0, column=1, sticky="nsew")
        top = tk.Frame(stage, bg=PANEL)
        top.pack(fill="x", pady=(0, 9))
        self.preview_title = self.label(top, "Görüntü", 14, bold=True)
        self.preview_title.pack(side="left")
        self.frame_info = self.label(top, "", 10, MUTED)
        self.frame_info.pack(side="right")
        self.canvas = tk.Canvas(stage, bg=CANVAS, highlightthickness=0, cursor="crosshair")
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda _event: self.render())
        self.canvas.bind("<ButtonPress-1>", self.begin_roi)
        self.canvas.bind("<B1-Motion>", self.move_roi)
        self.canvas.bind("<ButtonRelease-1>", self.end_roi)

        style.configure("Posture.Horizontal.TProgressbar", troughcolor=BG, background=MINT,
                        bordercolor=BG, lightcolor=MINT, darkcolor=MINT, thickness=5)
        self.progress = ttk.Progressbar(stage, style="Posture.Horizontal.TProgressbar", maximum=100)
        self.progress.pack(fill="x", pady=(10, 4))
        self.status = self.label(stage, "Bir fotoğraf veya video aç.", 10, MUTED, anchor="w")
        self.status.pack(fill="x", pady=(0, 9))

        result = tk.Frame(stage, bg=PANEL)
        result.pack(fill="x")
        self.summary = []
        for title, color in zip(DISPLAY_LABELS, (BLUE, MINT, AMBER)):
            card = tk.Frame(result, bg=BG, padx=12, pady=7)
            card.pack(side="left", fill="x", expand=True, padx=(0, 6))
            self.label(card, title, 10, color, BG, bold=True).pack(anchor="w")
            value = self.label(card, "—", 16, background=BG, bold=True)
            value.pack(anchor="w")
            self.summary.append(value)
        output_actions = tk.Frame(result, bg=PANEL)
        output_actions.pack(side='right', padx=(4, 0))
        self.save_button = self.button(output_actions, 'Sonucu kaydet', self.save_output)
        self.open_button = self.button(output_actions, 'Sonucu aç', self.open_output)
        self.save_button.pack(side='left', padx=(0, 4))
        self.open_button.pack(side='left')
        self.update_buttons()

    def update_buttons(self):
        self.pick_button.configure(state='disabled' if self.busy else 'normal')
        self.reset_button.configure(state="normal" if self.frame is not None and not self.busy else "disabled")
        self.analyze_button.configure(state="normal" if self.source and self.region_ready and not self.busy else "disabled")
        self.cancel_button.configure(state="normal" if self.busy and not self.cancel.is_set() else "disabled")
        self.open_button.configure(state="normal" if self.output and not self.busy else "disabled")
        self.save_button.configure(state="normal" if self.output and not self.busy else "disabled")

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
            "Test klipleri: Huimin Liu, CattleBehaviours6. CC BY 4.0.\nhttps://doi.org/10.5281/zenodo.23064957\n\n"
            "Fotoğraf kredileri ve lisansları her test örneğinin altında bulunur.",
            parent=self.window,
        )

    def open_gallery_sample(self, path, roi, expected):
        self.tabs.select(self.analysis_page)
        if self.busy:
            self.report('Devam eden analizin tamamlanmasını bekle.')
        elif self.load(path, roi, expected):
            self.start()

    def load(self, path, roi=None, expected=None):
        if self.busy:
            return False
        try:
            self.frame = read_preview(path, path.suffix.lower() in VIDEO_TYPES)
        except (OSError, ValueError, cv2.error) as error:
            self.report(str(error), RED)
            return False
        self.source = path
        self.expected = expected
        self.roi = roi
        self.anchor = self.hover = None
        self.region_ready = expected is not None
        self.name_label.configure(text=path.name)
        height, width = self.frame.shape[:2]
        media_type = "Video" if path.suffix.lower() in VIDEO_TYPES else "Fotoğraf"
        self.frame_info.configure(text=f"{media_type}  ·  {width} × {height}")
        self.clear_result()
        self.region_label.configure(text='Testteki bölge' if roi else ('Tam kare' if self.region_ready else 'Alan seçilmedi'))
        self.report(f'Gerçek duruş {DISPLAY_LABELS[expected]}. Analiz et tuşuna bas.' if expected is not None
                    else 'İneğin etrafına kutu çiz veya Tam kareyi kullan tuşuna bas.')
        self.render()
        self.update_buttons()
        return True

    def clear_result(self):
        if self.output is not None:
            try:
                self.output.unlink(missing_ok=True)
            except OSError:
                pass
        self.output = None
        self.result_frame = None
        self.preview_title.configure(text='Görüntü')
        self.progress.configure(value=0)
        for value in self.summary:
            value.configure(text="—")

    def reset_roi(self):
        self.roi = self.anchor = self.hover = None
        self.region_ready = True
        self.expected = None
        self.region_label.configure(text="Tam kare")
        self.clear_result()
        self.report('Tam kare seçildi. Analiz et tuşuna bas.')
        self.render()
        self.update_buttons()

    def render(self):
        canvas = self.canvas
        canvas.delete("all")
        width, height = max(1, canvas.winfo_width()), max(1, canvas.winfo_height())
        if self.frame is None:
            canvas.create_text(width / 2, height / 2, text="Başlamak için bir fotoğraf veya video aç", fill='#D6EBE1',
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
                                     outline='#A4FFDA', width=3, tags="selection")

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
            self.region_ready = True
            self.expected = None
            self.region_label.configure(text=f"Özel bölge  ·  {width} × {height} piksel")
            self.report("Bölge seçildi. Analizi başlatabilirsin.")
        self.draw_selection()
        self.update_buttons()

    def start(self):
        if self.busy or not self.source or not self.region_ready:
            return
        video = self.source.suffix.lower() in VIDEO_TYPES
        extension = ".mp4" if video else ".png"
        self.job_number += 1
        target = Path(self.work_dir.name) / f'analiz-{self.job_number}{extension}'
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
                counts = analyze_video(VIDEO_MODEL, source, target, roi, on_progress=self.progress_update,
                                       is_cancelled=self.cancel.is_set)
                annotated = read_preview(target, True)
            else:
                label, annotated = analyze_image(PHOTO_MODEL, frame, roi)
                if self.cancel.is_set():
                    raise AnalysisCancelled()
                encoded, image = cv2.imencode(".png", annotated)
                if not encoded:
                    raise ValueError("PNG çıktısı oluşturulamadı.")
                target.write_bytes(image.tobytes())
                counts = [int(label == i) for i in range(len(DISPLAY_LABELS))]
            self.jobs.put(("done", (target, annotated, counts, video)))
        except AnalysisCancelled:
            self.jobs.put(("stopped", None))
        except (OSError, ValueError, KeyError, cv2.error) as error:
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
                if video:
                    self.preview_title.configure(text='Analiz sonucu')
                    self.report(f'{sum(counts)} kare işlendi. Sonucu açabilir veya kaydedebilirsin.', MINT)
                else:
                    index = counts.index(1)
                    label = DISPLAY_LABELS[index]
                    self.preview_title.configure(text=f'Tahmin  {label}')
                    expected = f'  ·  Gerçek duruş {DISPLAY_LABELS[self.expected]}' if self.expected is not None else ''
                    color = AMBER if index == 2 else (RED if self.expected is not None and self.expected != index else MINT)
                    self.report(f'{label}{expected}', color)
                self.render()
            elif kind == "stopped":
                self.report("Analiz durduruldu.")
                self.progress.configure(value=0)
            else:
                self.report(f"Analiz tamamlanamadı. {value}", RED)
            self.update_buttons()
        if self.closing and not self.busy:
            self.destroy()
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

    def save_output(self):
        if not self.output:
            return
        extension = self.output.suffix
        location = filedialog.asksaveasfilename(
            parent=self.window, title='Sonucu kaydet', defaultextension=extension,
            initialfile=f'{self.source.stem}_sonuc{extension}',
            filetypes=[('MP4 video','*.mp4')] if extension=='.mp4' else [('PNG görüntü','*.png')],
        )
        if not location:
            return
        path = Path(location)
        if path.resolve() == self.source.resolve() or path.suffix.lower() != extension:
            self.report(f'Girdiden farklı bir {extension} çıktı seç.', RED)
            return
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, suffix=extension, delete=False) as stream:
                staging = Path(stream.name)
            try:
                shutil.copyfile(self.output, staging)
                staging.replace(path)
            finally:
                staging.unlink(missing_ok=True)
        except OSError as error:
            self.report(str(error), RED)
        else:
            self.report(f'{path.name} kaydedildi.', MINT)

    def destroy(self):
        self.work_dir.cleanup()
        self.window.destroy()

    def close(self):
        if self.busy:
            self.closing = True
            self.request_cancel()
        else:
            self.destroy()


def main():
    window = tk.Tk()
    Application(window)
    window.mainloop()


if __name__ == "__main__":
    main()
