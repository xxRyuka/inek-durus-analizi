"""Eğitimden ayrı fotoğraf ve video örnekleri için sonuç tarayıcısı."""

import json
import tkinter as tk
import webbrowser
from tkinter import ttk

import cv2

from inek_durus import DISPLAY_LABELS, read_preview, roi_from_bounds


PANEL = '#FFFFFF'
INK = '#192E27'
MUTED = '#4B6259'
LINE = '#DDE9E3'
GREEN = '#12614D'
BLUE = '#275C8C'
BAD = '#9A3527'
WARN = '#825615'
VERDICTS = {'correct': ('Doğru', GREEN), 'wrong': ('Hatalı', BAD), 'review': ('Kontrol gerekli', WARN)}


class InternetGallery:
    def __init__(self, host, root, open_sample):
        self.host = host
        self.root = root
        self.open_sample = open_sample
        self.collection = {}
        self.results = {}
        self.frame = None
        self.sample = None
        self.image = None
        self.media = tk.StringVar(host, value='Fotoğraflar')
        self.filter = tk.StringVar(host, value='Tümü')
        self.build()
        try:
            self.load_catalog()
        except (OSError, ValueError, KeyError) as error:
            self.stats.configure(text=f'Test dosyaları hazırlanıyor veya okunamadı. {error}')
        else:
            self.update_list()

    @staticmethod
    def label(host, text='', size=11, color=INK, bold=False, **kwargs):
        return tk.Label(host, text=text, bg=PANEL, fg=color, font=('Segoe UI', size, 'bold' if bold else 'normal'), **kwargs)

    def build(self):
        toolbar = tk.Frame(self.host, bg=PANEL, padx=15, pady=10)
        toolbar.pack(fill='x', pady=(0, 10))
        self.stats = self.label(toolbar, size=12, bold=True)
        self.stats.pack(side='left')
        ttk.Combobox(toolbar, textvariable=self.filter, values=('Tümü','Doğru','Hatalı','Kontrol gerekli'),
                     width=15, state='readonly').pack(side='right', padx=(7, 0))
        ttk.Combobox(toolbar, textvariable=self.media, values=('Fotoğraflar','Videolar'),
                     width=12, state='readonly').pack(side='right')
        self.filter.trace_add('write', self.update_list)
        self.media.trace_add('write', self.update_list)
        self.total_counts = self.label(self.host, size=10, color=MUTED)
        self.total_counts.pack(anchor='w', pady=(0, 8))

        body = tk.Frame(self.host, bg=self.host.cget('bg'))
        body.pack(fill='both', expand=True)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)
        listing = tk.Frame(body, bg=PANEL, padx=10, pady=10)
        listing.grid(row=0, column=0, sticky='ns', padx=(0, 10))
        self.label(listing, 'Test örnekleri', 13, bold=True).pack(anchor='w', pady=(0, 8))
        table_frame = tk.Frame(listing, bg=PANEL)
        table_frame.pack(fill='both', expand=True)
        self.table = ttk.Treeview(table_frame, columns=('id','expected','prediction'), show='headings', selectmode='browse')
        for col, caption, width in (('id','Örnek',56),('expected','Gerçek',76),('prediction','Model tahmini',121)):
            self.table.heading(col, text=caption)
            self.table.column(col, width=width, stretch=False, anchor='w')
        for tag, (_, color) in VERDICTS.items():
            self.table.tag_configure(tag, foreground=color)
        scroll = ttk.Scrollbar(table_frame, orient='vertical', command=self.table.yview)
        self.table.configure(yscrollcommand=scroll.set)
        self.table.pack(side='left', fill='both', expand=True)
        scroll.pack(side='right', fill='y')
        self.table.bind('<<TreeviewSelect>>', self.select)

        preview = tk.Frame(body, bg=PANEL, padx=12, pady=10)
        preview.grid(row=0, column=1, sticky='nsew')
        self.heading = self.label(preview, 'Bir test örneği seç', 14, bold=True)
        self.heading.pack(anchor='w', pady=(0, 7))
        self.canvas = tk.Canvas(preview, highlightthickness=0, bg='#182E28')
        self.canvas.pack(fill='both', expand=True)
        self.canvas.bind('<Configure>', lambda _event: self.render())

        comparisons = tk.Frame(preview, bg=PANEL)
        comparisons.pack(fill='x', pady=(8, 2))
        self.expected = self.label(comparisons, size=12, bold=True)
        self.expected.pack(side='left', padx=(0, 22))
        self.prediction = self.label(comparisons, size=12, bold=True)
        self.prediction.pack(side='left')
        self.verdict = self.label(comparisons, size=12, bold=True)
        self.verdict.pack(side='right')
        tools = tk.Frame(preview, bg=PANEL)
        tools.pack(fill='x', pady=(5, 0))
        self.credit = self.label(tools, size=9, color=MUTED, anchor='w', wraplength=380, justify='left')
        self.credit.pack(side='left', fill='x', expand=True)
        self.retest = ttk.Button(tools, text='Bu örneği analiz et', command=self.open_current, state='disabled')
        self.retest.pack(side='right', padx=(6, 0))
        self.source_button = ttk.Button(tools, text='Kaynak', command=self.open_source, state='disabled')
        self.source_button.pack(side='right', padx=(6, 0))

    def load_catalog(self):
        folder = self.root / 'evaluation'
        photos = json.loads((folder/'fresh.json').read_text(encoding='utf-8'))['samples']
        videos = json.loads((folder/'clips.json').read_text(encoding='utf-8'))['samples']
        report = json.loads((folder/'fresh_results.json').read_text(encoding='utf-8'))
        self.collection = {
            'Fotoğraflar': {item['id']: {**item, 'path': folder/'photos'/(item['id']+'.jpg')} for item in photos},
            'Videolar': {item['id']: {**item, 'path': folder/'clips'/(item['id']+'.mp4')} for item in videos},
        }
        self.results = {row['id']: row for section in ('photos','videos') for row in report[section]['samples']}
        self.total_counts.configure(text=(f'Eğitimden ayrı {len(photos)} fotoğraf ve {len(videos)} klip. '
                                         'Yeşil kutu fotoğrafta ölçülen ineği gösterir.'))

    def update_list(self, *_args):
        self.table.delete(*self.table.get_children())
        items = self.collection.get(self.media.get(), {})
        rows = [self.results[code] for code in items]
        counts = {key: sum(row['verdict']==key for row in rows) for key in VERDICTS}
        self.stats.configure(text=(f'{len(rows)} {"fotoğraf" if self.media.get()=="Fotoğraflar" else "klip"}'
                                   f'  ·  {counts["correct"]} doğru  ·  {counts["wrong"]} hatalı'
                                   f'  ·  {counts["review"]} kontrol gerekli'))
        selected = self.filter.get()
        for row in rows:
            verdict = row['verdict']
            if selected == 'Tümü' or VERDICTS[verdict][0] == selected:
                code = row['id']
                self.table.insert('', 'end', iid=code, values=(code, DISPLAY_LABELS[row['expected']],
                                  DISPLAY_LABELS[row['prediction']]), tags=(verdict,))
        if self.table.get_children():
            first = self.table.get_children()[0]
            self.table.selection_set(first)
            self.table.see(first)
            self.select()
        else:
            self.frame = self.sample = None
            self.heading.configure(text='Bu filtreye uyan örnek yok')
            for label in (self.expected, self.prediction, self.verdict, self.credit):
                label.configure(text='')
            self.retest.configure(state='disabled')
            self.source_button.configure(state='disabled')
            self.render()

    def select(self, _event=None):
        selected = self.table.selection()
        if not selected:
            return
        code = selected[0]
        self.sample = item = self.collection[self.media.get()][code]
        row = self.results[code]
        title = f'Fotoğraf {code}' if item['path'].suffix=='.jpg' else f'Klip {code} · 11 karede ölçüldü'
        self.heading.configure(text=title)
        title, color = VERDICTS[row['verdict']]
        self.expected.configure(text=f'Gerçek   {DISPLAY_LABELS[row["expected"]]}')
        self.prediction.configure(text=f'Model   {DISPLAY_LABELS[row["prediction"]]}', fg=color)
        self.verdict.configure(text=title, fg=color)
        self.credit.configure(text=' · '.join(value for value in (item.get('artist'), item.get('license')) if value))
        try:
            self.frame = read_preview(item['path'], item['path'].suffix=='.mp4')
        except (OSError, ValueError, cv2.error) as error:
            self.frame = None
            self.heading.configure(text=f'{code} açılamadı. {error}')
        self.retest.configure(state='normal' if self.frame is not None else 'disabled')
        self.source_button.configure(state='normal')
        self.render()

    def render(self):
        self.canvas.delete('all')
        if self.frame is None:
            return
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        h, w = self.frame.shape[:2]
        scale = min(width/w, height/h)
        dw, dh = max(1, round(w*scale)), max(1, round(h*scale))
        x, y = (width-dw)//2, (height-dh)//2
        frame = cv2.resize(self.frame, (dw,dh), interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
        self.image = tk.PhotoImage(data=cv2.imencode('.ppm',frame)[1].tobytes(), format='PPM')
        self.canvas.create_image(x, y, anchor='nw', image=self.image)
        roi = self.sample.get('roi')
        if roi:
            left, top, right, bottom = roi
            self.canvas.create_rectangle(x+left*dw, y+top*dh, x+right*dw, y+bottom*dh,
                                         outline='#A4FFDA', width=3)

    def open_current(self):
        item = self.sample
        self.open_sample(item['path'], roi_from_bounds(self.frame, item.get('roi')), item['class_id'])

    def open_source(self):
        if self.sample:
            webbrowser.open(self.sample['page'])
