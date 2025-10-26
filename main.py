import cv2
import numpy as np
import tkinter as tk
from PIL import Image, ImageTk
import threading
import time
import os
from tkinter import filedialog, messagebox
from playsound import playsound

class Filtros:
    def __init__(self):
        pass
    def to_gray(self, bgr):
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    def negative(self, bgr):
        return 255 - bgr
    def otsu_binary(self, bgr):
        gray = self.to_gray(bgr)
        blur = cv2.GaussianBlur(gray, (5,5), 0)
        _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return th
    def mean_blur(self, bgr, ksize=5):
        return cv2.blur(bgr, (ksize, ksize))
    def median_blur(self, bgr, ksize=5):
        if ksize % 2 == 0:
            ksize += 1
        return cv2.medianBlur(bgr, ksize)
    def canny(self, bgr, low=50, high=150):
        gray = self.to_gray(bgr)
        return cv2.Canny(gray, low, high)
    def erode(self, bgr, k=3, it=1):
        kernel = np.ones((k,k), np.uint8)
        return cv2.erode(bgr, kernel, iterations=it)
    def dilate(self, bgr, k=3, it=1):
        kernel = np.ones((k,k), np.uint8)
        return cv2.dilate(bgr, kernel, iterations=it)
    def open(self, bgr, k=3):
        kernel = np.ones((k,k), np.uint8)
        return cv2.morphologyEx(bgr, cv2.MORPH_OPEN, kernel)
    def close(self, bgr, k=3):
        kernel = np.ones((k,k), np.uint8)
        return cv2.morphologyEx(bgr, cv2.MORPH_CLOSE, kernel)
    def _ensure_binary(self, src):
        if src is None:
            return None
        if len(src.shape) == 3:
            gray = self.to_gray(src)
        else:
            gray = src
        if gray.dtype != np.uint8:
            gray = (255 * (gray / gray.max())).astype(np.uint8) if gray.max() > 0 else gray.astype(np.uint8)
        blur = cv2.GaussianBlur(gray, (5,5), 0)
        _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return th

class Analise:
    def __init__(self, app):
        self.app = app
    def run_analysis(self):
        source_bgr = None
        if self.app.running:
            with self.app.lock:
                source_bgr = self.app.frame.copy() if self.app.frame is not None else None
        else:
            source_bgr = self.app.image_bgr.copy() if self.app.image_bgr is not None else None
        if source_bgr is None:
            messagebox.showinfo("Info", "Nenhuma imagem disponível para análise.")
            return
        choice = self.app.analysis_var.get()
        self.app.results_text.delete("1.0", tk.END)
        gray = cv2.cvtColor(source_bgr, cv2.COLOR_BGR2GRAY)
        binary = self.app.filtros._ensure_binary(source_bgr)
        if choice == "Histograma (Tonais ou Binário)":
            self.app.results_text.insert(tk.END, "Histograma gerado (escala de cinza e binário).\n")
            self._show_histograms(gray, binary)
        elif choice == "Área (pixels brancos)":
            area = int(np.count_nonzero(binary == 255))
            self.app.results_text.insert(tk.END, f"Área (pixels brancos): {area}\n")
        elif choice == "Perímetro (contorno)":
            perimeter = self._compute_perimeter(binary)
            self.app.results_text.insert(tk.END, f"Perímetro total: {perimeter:.2f}\n")
        elif choice == "Diâmetro (máx. distância)":
            diameter = self._compute_diameter(binary)
            self.app.results_text.insert(tk.END, f"Diâmetro máximo: {diameter:.2f} px\n")
        elif choice == "Contagem de objetos (crescimento de região)":
            count, labeled = self._region_growth_count(binary)
            self.app.results_text.insert(tk.END, f"Objetos encontrados: {count}\n")
            self._show_label_overlay(source_bgr, labeled)
        else:
            self.app.results_text.insert(tk.END, "Selecione uma análise válida.\n")
    def _histogram_image(self, img_gray):
        hist_size = 256
        hist = cv2.calcHist([img_gray], [0], None, [hist_size], [0, 256]).flatten()
        hist_norm = hist / (hist.max() if hist.max() > 0 else 1)
        w, h = 512, 200
        hist_img = np.full((h, w, 3), 255, dtype=np.uint8)
        for i in range(hist_size):
            x = int(i * (w / hist_size))
            y = int(hist_norm[i] * (h - 20))
            cv2.line(hist_img, (x, h-1), (x, h-1 - int(y)), (50, 50, 220), 1)
        cv2.rectangle(hist_img, (0, 0), (w-1, h-1), (0, 0, 0), 1)
        cv2.putText(hist_img, "Histograma", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 1)
        return hist_img
    def _show_histograms(self, gray, binary):
        hist_gray_bgr = self._histogram_image(gray)
        hist_bin_bgr = self._histogram_image(binary)
        self._show_image(hist_gray_bgr, "Histograma - Tons de Cinza")
        self._show_image(hist_bin_bgr, "Histograma - Binário")
    def _compute_perimeter(self, binary):
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        return sum(cv2.arcLength(c, True) for c in contours)
    def _compute_diameter(self, binary):
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        max_d = 0.0
        for c in contours:
            hull = cv2.convexHull(c)
            if hull is None or len(hull) < 2:
                continue
            pts = hull.reshape(-1, 2)
            for i in range(len(pts)):
                for j in range(i+1, len(pts)):
                    d = np.linalg.norm(pts[i] - pts[j])
                    if d > max_d:
                        max_d = d
        return max_d
    def _region_growth_count(self, binary):
        h, w = binary.shape
        visited = np.zeros_like(binary, dtype=np.uint8)
        label_img = np.zeros((h, w), dtype=np.int32)
        label = 0
        neighbors = [(-1,-1), (-1,0), (-1,1), (0,-1), (0,1), (1,-1), (1,0), (1,1)]
        for y in range(h):
            for x in range(w):
                if binary[y, x] == 255 and visited[y, x] == 0:
                    label += 1
                    queue = [(y, x)]
                    visited[y, x] = 1
                    label_img[y, x] = label
                    while queue:
                        cy, cx = queue.pop(0)
                        for dy, dx in neighbors:
                            ny, nx = cy + dy, cx + dx
                            if 0 <= ny < h and 0 <= nx < w:
                                if binary[ny, nx] == 255 and visited[ny, nx] == 0:
                                    visited[ny, nx] = 1
                                    label_img[ny, nx] = label
                                    queue.append((ny, nx))
        return label, label_img
    def _show_label_overlay(self, bgr, labels):
        max_label = int(labels.max())
        if max_label <= 0:
            self.app.results_text.insert(tk.END, "Nenhum objeto para visualizar.\n")
            return
        rng = np.random.default_rng(42)
        colors = rng.integers(0, 255, size=(max_label+1, 3), dtype=np.uint8)
        overlay = np.zeros_like(bgr)
        h, w = labels.shape
        for y in range(h):
            for x in range(w):
                lbl = labels[y, x]
                overlay[y, x] = colors[lbl] if lbl >= 0 and lbl <= max_label else (0,0,0)
        blend = cv2.addWeighted(bgr, 0.6, overlay, 0.4, 0.0)
        self._show_image(blend, "Objetos rotulados (overlay)")
    def _show_image(self, bgr, title):
        top = tk.Toplevel(self.app.root)
        top.title(title)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        tkimg = ImageTk.PhotoImage(pil)
        lbl = tk.Label(top, image=tkimg)
        lbl.image = tkimg
        lbl.pack()

class App:
    def __init__(self, root):
        self.root = root
        self.root.title("Trabalho Prático PDI")
        self.frame = None
        self.image_bgr = None
        self.original_image_bgr = None
        self.running = False
        self.lock = threading.Lock()
        self.cap = None
        self.filtros = Filtros()
        self.analise = Analise(self)
        self.tracker = None
        self.tracking = False
        self.tracker_bbox = None
        self.track_thread = None
        self.playing_threads = []
        self.sound_path = None
        self.build_ui()
        self.update_interval = 30
    def build_ui(self):
        self.left_frame = tk.Frame(self.root)
        self.left_frame.pack(side=tk.LEFT, padx=5, pady=5)
        self.canvas = tk.Label(self.left_frame, bd=2, relief=tk.SUNKEN)
        self.canvas.pack()
        self.controls = tk.Frame(self.root)
        self.controls.pack(side=tk.RIGHT, fill=tk.Y, padx=5, pady=5)
        btn_load = tk.Button(self.controls, text="Abrir Imagem", width=20, command=self.open_image)
        btn_load.pack(pady=2)
        btn_save = tk.Button(self.controls, text="Salvar Imagem Atual", width=20, command=self.save_image)
        btn_save.pack(pady=2)
        btn_cam = tk.Button(self.controls, text="Abrir Câmera", width=20, command=self.open_camera)
        btn_cam.pack(pady=2)
        btn_stop = tk.Button(self.controls, text="Parar Câmera", width=20, command=self.stop_camera)
        btn_stop.pack(pady=2)
        btn_reset = tk.Button(self.controls, text="Restaurar Original", width=20, command=self.reset_original)
        btn_reset.pack(pady=2)
        sep = tk.Label(self.controls, text="--- Conversões ---")
        sep.pack(pady=4)
        btn_gray = tk.Button(self.controls, text="Converter para Cinza", width=20, command=self.convert_gray)
        btn_gray.pack(pady=2)
        btn_neg = tk.Button(self.controls, text="Negativo", width=20, command=self.convert_negative)
        btn_neg.pack(pady=2)
        btn_otsu = tk.Button(self.controls, text="Binário (Otsu)", width=20, command=self.convert_otsu)
        btn_otsu.pack(pady=2)
        sep2 = tk.Label(self.controls, text="--- Filtros ---")
        sep2.pack(pady=4)
        self.ksize_var = tk.IntVar(value=5)
        tk.Label(self.controls, text="Tamanho kernel").pack()
        tk.Scale(self.controls, from_=1, to=31, orient=tk.HORIZONTAL, variable=self.ksize_var).pack()
        btn_mean = tk.Button(self.controls, text="Suavização Média", width=20, command=self.apply_mean)
        btn_mean.pack(pady=2)
        btn_median = tk.Button(self.controls, text="Suavização Mediana", width=20, command=self.apply_median)
        btn_median.pack(pady=2)
        btn_canny = tk.Button(self.controls, text="Detector Canny", width=20, command=self.apply_canny)
        btn_canny.pack(pady=2)
        sep3 = tk.Label(self.controls, text="--- Morfologia ---")
        sep3.pack(pady=4)
        self.morph_k = tk.IntVar(value=3)
        tk.Label(self.controls, text="Kernel morfologia").pack()
        tk.Scale(self.controls, from_=1, to=31, orient=tk.HORIZONTAL, variable=self.morph_k).pack()
        btn_erode = tk.Button(self.controls, text="Erosão", width=20, command=self.apply_erode)
        btn_erode.pack(pady=2)
        btn_dilate = tk.Button(self.controls, text="Dilatação", width=20, command=self.apply_dilate)
        btn_dilate.pack(pady=2)
        btn_open = tk.Button(self.controls, text="Abertura", width=20, command=self.apply_open)
        btn_open.pack(pady=2)
        btn_close = tk.Button(self.controls, text="Fechamento", width=20, command=self.apply_close)
        btn_close.pack(pady=2)
        sep4 = tk.Label(self.controls, text="--- Análises ---")
        sep4.pack(pady=4)
        self.analysis_var = tk.StringVar(value="Histograma (Tonais ou Binário)")
        options = ["Histograma (Tonais ou Binário)", "Área (pixels brancos)", "Perímetro (contorno)", "Diâmetro (máx. distância)", "Contagem de objetos (crescimento de região)"]
        self.analysis_menu = tk.OptionMenu(self.controls, self.analysis_var, *options)
        self.analysis_menu.pack(pady=2)
        btn_run_analysis = tk.Button(self.controls, text="Executar Análise", width=20, command=self.analise.run_analysis)
        btn_run_analysis.pack(pady=2)
        self.results_text = tk.Text(self.controls, width=40, height=10)
        self.results_text.pack(pady=2)
        sep5 = tk.Label(self.controls, text="--- Rastreamento ---")
        sep5.pack(pady=4)
        btn_select_roi = tk.Button(self.controls, text="Selecionar ROI (Clique na imagem)", width=25, command=self.select_roi_mode)
        btn_select_roi.pack(pady=2)
        btn_start_track = tk.Button(self.controls, text="Iniciar Rastreador (CSRT)", width=25, command=self.start_tracker)
        btn_start_track.pack(pady=2)
        btn_stop_track = tk.Button(self.controls, text="Parar Rastreador", width=25, command=self.stop_tracker)
        btn_stop_track.pack(pady=2)
        btn_choose_sound = tk.Button(self.controls, text="Escolher Música (.mp3/.wav)", width=25, command=self.choose_sound)
        btn_choose_sound.pack(pady=2)
        btn_test_sound = tk.Button(self.controls, text="Tocar Música Teste", width=25, command=self.test_sound)
        btn_test_sound.pack(pady=2)
        self.status_label = tk.Label(self.controls, text="Status: Pronto")
        self.status_label.pack(pady=6)
        self.canvas.bind("<Button-1>", self.on_canvas_click)
        self.roi_selecting = False
        self.roi_start = None
        self.roi_end = None
        self.display_image = None
    def open_image(self):
        path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.png *.jpeg *.bmp")])
        if not path:
            return
        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            messagebox.showerror("Erro", "Não foi possível abrir a imagem.")
            return
        self.stop_camera()
        self.image_bgr = img
        try:
            self.original_image_bgr = img.copy()
        except Exception:
            self.original_image_bgr = None
        self.show_on_canvas(img)
        self.status_label.config(text=f"Imagem carregada: {os.path.basename(path)}")
    def save_image(self):
        if self.image_bgr is None and self.frame is None:
            messagebox.showinfo("Info", "Nenhuma imagem para salvar.")
            return
        src = self.image_bgr if self.image_bgr is not None else self.frame
        path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png"), ("JPG", "*.jpg")])
        if not path:
            return
        ext = os.path.splitext(path)[1].lower()
        if ext in [".jpg", ".jpeg"]:
            cv2.imencode(".jpg", src)[1].tofile(path)
        else:
            cv2.imencode(".png", src)[1].tofile(path)
        messagebox.showinfo("Info", "Imagem salva.")
    def open_camera(self):
        if self.running:
            return
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            messagebox.showerror("Erro", "Não foi possível abrir a câmera.")
            return
        self.running = True
        thread = threading.Thread(target=self._camera_loop, daemon=True)
        thread.start()
        self.status_label.config(text="Câmera aberta")
    def _camera_loop(self):
        while self.running and self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                break
            with self.lock:
                self.frame = frame.copy()
            self.show_on_canvas(frame)
            time.sleep(self.update_interval/1000.0)
        self.running = False
        if self.cap and self.cap.isOpened():
            self.cap.release()
        self.status_label.config(text="Câmera parada")
    def stop_camera(self):
        if self.running:
            self.running = False
            time.sleep(0.1)
        if self.cap:
            try:
                if self.cap.isOpened():
                    self.cap.release()
            except:
                pass
        self.status_label.config(text="Câmera parada")
    def show_on_canvas(self, bgr):
        h, w = bgr.shape[:2]
        maxw = 640
        scale = 1.0
        if w > maxw:
            scale = maxw / w
        nw, nh = int(w*scale), int(h*scale)
        rgb = cv2.cvtColor(cv2.resize(bgr, (nw, nh)), cv2.COLOR_BGR2RGB)
        im = Image.fromarray(rgb)
        self.display_image = im
        tkimg = ImageTk.PhotoImage(im)
        self.canvas.config(image=tkimg)
        self.canvas.image = tkimg
    def reset_original(self):
        """Restaura a imagem ou câmera ao estado original (sem filtros).
        - Se a câmera estiver aberta (running), volta a mostrar o feed da câmera.
        - Se uma imagem foi carregada e temos a cópia original, restaura-a.
        """
        if self.running:
            # quando a câmera está rodando, limpar qualquer imagem estática e mostrar o frame vivo
            self.image_bgr = None
            with self.lock:
                if self.frame is not None:
                    self.show_on_canvas(self.frame)
            self.status_label.config(text="Câmera restaurada ao original")
            return
        if self.original_image_bgr is not None:
            try:
                self.image_bgr = self.original_image_bgr.copy()
                self.show_on_canvas(self.image_bgr)
                self.status_label.config(text="Imagem restaurada ao original")
            except Exception:
                messagebox.showinfo("Info", "Falha ao restaurar a imagem original.")
        else:
            messagebox.showinfo("Info", "Nenhum original salvo para restaurar.")
    def convert_gray(self):
        src = self._current_source()
        if src is None:
            messagebox.showinfo("Info", "Nenhuma imagem disponível.")
            return
        if not self.running and self.original_image_bgr is None and src is not None:
            try:
                self.original_image_bgr = src.copy()
            except Exception:
                self.original_image_bgr = None
        out = self.filtros.to_gray(src)
        out_bgr = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
        self._set_result(out_bgr, "Convertido para cinza")
    def convert_negative(self):
        src = self._current_source()
        if src is None:
            messagebox.showinfo("Info", "Nenhuma imagem disponível.")
            return
        if not self.running and self.original_image_bgr is None and src is not None:
            try:
                self.original_image_bgr = src.copy()
            except Exception:
                self.original_image_bgr = None
        out = self.filtros.negative(src)
        self._set_result(out, "Negativo aplicado")
    def convert_otsu(self):
        src = self._current_source()
        if src is None:
            messagebox.showinfo("Info", "Nenhuma imagem disponível.")
            return
        if not self.running and self.original_image_bgr is None and src is not None:
            try:
                self.original_image_bgr = src.copy()
            except Exception:
                self.original_image_bgr = None
        th = self.filtros.otsu_binary(src)
        out = cv2.cvtColor(th, cv2.COLOR_GRAY2BGR)
        self._set_result(out, "Binário (Otsu)")
    def apply_mean(self):
        src = self._current_source()
        if src is None:
            messagebox.showinfo("Info", "Nenhuma imagem disponível.")
            return
        if not self.running and self.original_image_bgr is None and src is not None:
            try:
                self.original_image_bgr = src.copy()
            except Exception:
                self.original_image_bgr = None
        k = max(1, self.ksize_var.get())
        if k % 2 == 0:
            k += 1
        out = self.filtros.mean_blur(src, k)
        self._set_result(out, f"Média (k={k})")
    def apply_median(self):
        src = self._current_source()
        if src is None:
            messagebox.showinfo("Info", "Nenhuma imagem disponível.")
            return
        if not self.running and self.original_image_bgr is None and src is not None:
            try:
                self.original_image_bgr = src.copy()
            except Exception:
                self.original_image_bgr = None
        k = max(1, self.ksize_var.get())
        if k % 2 == 0:
            k += 1
        out = self.filtros.median_blur(src, k)
        self._set_result(out, f"Mediana (k={k})")
    def apply_canny(self):
        src = self._current_source()
        if src is None:
            messagebox.showinfo("Info", "Nenhuma imagem disponível.")
            return
        if not self.running and self.original_image_bgr is None and src is not None:
            try:
                self.original_image_bgr = src.copy()
            except Exception:
                self.original_image_bgr = None
        out = self.filtros.canny(src)
        out_bgr = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
        self._set_result(out_bgr, "Canny aplicado")
    def apply_erode(self):
        src = self._current_source()
        if src is None:
            messagebox.showinfo("Info", "Nenhuma imagem disponível.")
            return
        if not self.running and self.original_image_bgr is None and src is not None:
            try:
                self.original_image_bgr = src.copy()
            except Exception:
                self.original_image_bgr = None
        k = max(1, self.morph_k.get())
        out = self.filtros.erode(src, k, it=1)
        self._set_result(out, f"Erosão (k={k})")
    def apply_dilate(self):
        src = self._current_source()
        if src is None:
            messagebox.showinfo("Info", "Nenhuma imagem disponível.")
            return
        if not self.running and self.original_image_bgr is None and src is not None:
            try:
                self.original_image_bgr = src.copy()
            except Exception:
                self.original_image_bgr = None
        k = max(1, self.morph_k.get())
        out = self.filtros.dilate(src, k, it=1)
        self._set_result(out, f"Dilatação (k={k})")
    def apply_open(self):
        src = self._current_source()
        if src is None:
            messagebox.showinfo("Info", "Nenhuma imagem disponível.")
            return
        if not self.running and self.original_image_bgr is None and src is not None:
            try:
                self.original_image_bgr = src.copy()
            except Exception:
                self.original_image_bgr = None
        k = max(1, self.morph_k.get())
        out = self.filtros.open(src, k)
        self._set_result(out, f"Abertura (k={k})")
    def apply_close(self):
        src = self._current_source()
        if src is None:
            messagebox.showinfo("Info", "Nenhuma imagem disponível.")
            return
        if not self.running and self.original_image_bgr is None and src is not None:
            try:
                self.original_image_bgr = src.copy()
            except Exception:
                self.original_image_bgr = None
        k = max(1, self.morph_k.get())
        out = self.filtros.close(src, k)
        self._set_result(out, f"Fechamento (k={k})")
    def _current_source(self):
        if self.running:
            with self.lock:
                return self.frame.copy() if self.frame is not None else None
        else:
            return self.image_bgr.copy() if self.image_bgr is not None else None
    def _set_result(self, bgr, status=""):
        if bgr is None:
            return
        self.image_bgr = bgr
        self.show_on_canvas(bgr)
        self.status_label.config(text=status)
    def select_roi_mode(self):
        if self.display_image is None:
            messagebox.showinfo("Info", "Abra uma imagem ou câmera primeiro.")
            return
        self.roi_selecting = True
        self.status_label.config(text="Modo seleção ROI: clique e arraste na imagem")
        self.canvas.bind("<ButtonPress-1>", self.roi_on_press)
        self.canvas.bind("<B1-Motion>", self.roi_on_motion)
        self.canvas.bind("<ButtonRelease-1>", self.roi_on_release)
    def on_canvas_click(self, event):
        pass
    def roi_on_press(self, event):
        if not self.roi_selecting:
            return
        self.roi_start = (event.x, event.y)
    def roi_on_motion(self, event):
        if not self.roi_selecting or self.roi_start is None:
            return
        self.roi_end = (event.x, event.y)
        im = self.display_image.copy()
        draw = Image.fromarray(np.array(im))
        cv = ImageTk.PhotoImage(draw)
        self.canvas.config(image=cv)
        self.canvas.image = cv
    def roi_on_release(self, event):
        if not self.roi_selecting or self.roi_start is None:
            self.roi_selecting = False
            return
        self.roi_end = (event.x, event.y)
        x1, y1 = self.roi_start
        x2, y2 = self.roi_end
        x1, x2 = sorted([x1, x2])
        y1, y2 = sorted([y1, y2])
        im_w, im_h = self.display_image.size
        disp_w = self.canvas.winfo_width() if self.canvas.winfo_width() > 1 else im_w
        scale_x = im_w / disp_w
        scale_y = scale_x
        rx1, ry1 = int(x1 * scale_x), int(y1 * scale_y)
        rx2, ry2 = int(x2 * scale_x), int(y2 * scale_y)
        with self.lock:
            src = self.frame.copy() if self.running and self.frame is not None else (self.image_bgr.copy() if self.image_bgr is not None else None)
        if src is None:
            messagebox.showinfo("Info", "Nenhuma imagem disponível para ROI.")
            self.roi_selecting = False
            return
        h, w = src.shape[:2]
        rx1 = int(rx1 * (w / im_w))
        rx2 = int(rx2 * (w / im_w))
        ry1 = int(ry1 * (h / im_h))
        ry2 = int(ry2 * (h / im_h))
        rx1, rx2 = max(0, min(rx1, w-1)), max(0, min(rx2, w-1))
        ry1, ry2 = max(0, min(ry1, h-1)), max(0, min(ry2, h-1))
        if rx2 - rx1 < 5 or ry2 - ry1 < 5:
            messagebox.showinfo("Info", "ROI muito pequena.")
            self.roi_selecting = False
            return
        self.tracker_bbox = (rx1, ry1, rx2 - rx1, ry2 - ry1)
        self.status_label.config(text=f"ROI selecionada: {self.tracker_bbox}")
        self.roi_selecting = False
        self.canvas.unbind("<ButtonPress-1>")
        self.canvas.unbind("<B1-Motion>")
        self.canvas.unbind("<ButtonRelease-1>")
    def start_tracker(self):
        if self.tracker_bbox is None:
            messagebox.showinfo("Info", "Selecione uma ROI primeiro.")
            return
        if self.tracking:
            return
        self.tracker = cv2.TrackerCSRT_create()
        init_frame = None
        with self.lock:
            init_frame = self.frame.copy() if self.running and self.frame is not None else (self.image_bgr.copy() if self.image_bgr is not None else None)
        if init_frame is None:
            messagebox.showinfo("Info", "Nenhuma imagem para iniciar o rastreador.")
            return
        ok = self.tracker.init(init_frame, tuple(self.tracker_bbox))
        if not ok:
            messagebox.showerror("Erro", "Falha ao inicializar o rastreador.")
            return
        self.tracking = True
        self.track_thread = threading.Thread(target=self._track_loop, daemon=True)
        self.track_thread.start()
        self.status_label.config(text="Rastreador iniciado")
    def _track_loop(self):
        last_seen = time.time()
        playing = False
        while self.tracking:
            src = None
            with self.lock:
                src = self.frame.copy() if self.running and self.frame is not None else (self.image_bgr.copy() if self.image_bgr is not None else None)
            if src is None:
                time.sleep(0.05)
                continue
            ok, bbox = self.tracker.update(src)
            if ok:
                last_seen = time.time()
                p1 = (int(bbox[0]), int(bbox[1]))
                p2 = (int(bbox[0] + bbox[2]), int(bbox[1] + bbox[3]))
                cv2.rectangle(src, p1, p2, (0,255,0), 2)
                self.tracker_bbox = (int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3]))
                self._set_result(src, "Rastreando objeto")
                if self.sound_path and not playing:
                    t = threading.Thread(target=self._play_sound_thread, args=(self.sound_path,), daemon=True)
                    t.start()
                    self.playing_threads.append(t)
                    playing = True
            else:
                self._set_result(src, "Objeto perdido")
                if time.time() - last_seen < 1.0:
                    pass
                else:
                    playing = False
            time.sleep(0.03)
    def stop_tracker(self):
        self.tracking = False
        self.tracker = None
        self.tracker_bbox = None
        self.status_label.config(text="Rastreador parado")
    def choose_sound(self):
        path = filedialog.askopenfilename(filetypes=[("Audio files", "*.mp3 *.wav")])
        if not path:
            return
        self.sound_path = path
        self.status_label.config(text=f"Música selecionada: {os.path.basename(path)}")
    def test_sound(self):
        if not self.sound_path:
            messagebox.showinfo("Info", "Selecione um arquivo de som primeiro.")
            return
        t = threading.Thread(target=self._play_sound_thread, args=(self.sound_path,), daemon=True)
        t.start()
        self.playing_threads.append(t)
    def _play_sound_thread(self, path):
        try:
            playsound(path)
        except Exception as e:
            try:
                messagebox.showerror("Erro", f"Não foi possível tocar o som: {e}")
            except:
                pass
    def on_close(self):
        self.stop_tracker()
        self.stop_camera()
        self.root.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()