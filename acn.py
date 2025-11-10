# cel.py
# Juego de la Vida ampliado para el taller
# - Vecindades: moore, von_neumann, custom5
# - Vecindad dinámica: dinamica_alianzas (alianzas temporales, punto 5.c)
# - Reglas del artículo (adopción IA) implementadas exactamente:
#     p = e*p1 + p2*(N/M), umbral p0 -> 0->1 si p>p0; 1 permanece 1.
# - Estadísticas y export CSV


import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button
import time
import os

class JuegoDeLaVida:
    def __init__(self, tamano=80, seed=None):
        self.tamano = tamano
        self.grid = np.zeros((tamano, tamano), dtype=int)
        self.generacion = 0
        self.corriendo = False

        # bordes y vecindad/reglas
        self.tipo_borde = 'muerto'        # 'muerto', 'vivo', 'patron'
        self.tipo_vecindad = 'moore'      # 'moore', 'von_neumann', 'custom5', 'dinamica_alianzas'
        self.tipo_regla = 'conway'        # 'conway' o 'articulo'

        # RNG
        self.rng = np.random.default_rng(seed)

        # --- Alianzas dinámicas (punto 5.c) ---
        self.alianzas = {}                # dict: (i,j) -> {(vi,vj): gen_inicio}
        self.duracion_alianza = 5        # duracion en generaciones (5 según taller)
        # prob_creacion_alianza por vecino (1/8 en el enunciado)
        self.prob_creacion_alianza = 1.0 / 8.0

        # --- Parámetros del artículo (se pueden ajustar) ---
        # p1: coef. propiedad de recursos (generado por célula con dist normal)
        self.mu_p1 = 0.5
        self.sigma_p1 = 0.1
        # p2: coef intercambio conocimiento ~ Uniform(0, r)
        self.r_p2 = 0.8
        # entorno e (puede ser global o por célula)
        self.e_entorno = 0.5
        # umbral p0 (artículo sugiere 0.6)
        self.p0 = 0.6

        # Para reproducibilidad de p1/p2 por célula si queremos (lazy init)
        self.p1_arr = None
        self.p2_arr = None

        # Historial de estadísticas
        self.hist_vivas = []

    def inicializar_aleatorio(self, densidad=0.25, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.grid = self.rng.choice([0, 1], size=(self.tamano, self.tamano),
                                    p=[1 - densidad, densidad])
        self.aplicar_bordes()
        self.generacion = 0
        self.alianzas = {}
        self.hist_vivas = []
        self.p1_arr = None
        self.p2_arr = None
    def aplicar_bordes(self):
        if self.tipo_borde == 'muerto':
            self.grid[0, :] = 0
            self.grid[-1, :] = 0
            self.grid[:, 0] = 0
            self.grid[:, -1] = 0
        elif self.tipo_borde == 'vivo':
            self.grid[0, :] = 1
            self.grid[-1, :] = 1
            self.grid[:, 0] = 1
            self.grid[:, -1] = 1
        elif self.tipo_borde == 'patron':
            patron = np.tile([1, 1, 0, 0], self.tamano // 4 + 1)[:self.tamano]
            self.grid[0, :] = patron
            self.grid[-1, :] = patron
            self.grid[:, 0] = patron
            self.grid[:, -1] = patron

    def contar_vecinos_moore(self):
        g = self.grid
        s = (np.roll(g,  1, 0) + np.roll(g, -1, 0) +
             np.roll(g,  1, 1) + np.roll(g, -1, 1) +
             np.roll(np.roll(g, 1, 0), 1, 1) + np.roll(np.roll(g, 1, 0), -1, 1) +
             np.roll(np.roll(g, -1, 0), 1, 1) + np.roll(np.roll(g, -1, 0), -1, 1))
        return s

    def contar_vecinos_von_neumann(self):
        g = self.grid
        s = (np.roll(g,  1, 0) + np.roll(g, -1, 0) +
             np.roll(g,  1, 1) + np.roll(g, -1, 1))
        return s

    def contar_vecinos_custom5(self):
        g = self.grid
        suma5 = np.zeros_like(g, dtype=int)
        for di in [-2, -1, 0, 1, 2]:
            for dj in [-2, -1, 0, 1, 2]:
                if di == 0 and dj == 0:
                    continue
                suma5 += np.roll(np.roll(g, di, 0), dj, 1)
        return suma5

    def actualizar_alianzas(self):
        """Crea y elimina alianzas según probabilidad y tiempo (duracion_alianza)."""
        n = self.tamano
        gen = self.generacion

        # Recorremos todas las celdas (podemos optimizar limitando a celdas con actividad)
        for i in range(n):
            for j in range(n):
                if (i, j) not in self.alianzas:
                    self.alianzas[(i, j)] = {}

                # 1) eliminar alianzas vencidas
                vigentes = {}
                for (vi, vj), gen_inicio in self.alianzas[(i, j)].items():
                    if gen - gen_inicio < self.duracion_alianza:
                        vigentes[(vi, vj)] = gen_inicio
                self.alianzas[(i, j)] = vigentes

                # 2) intentar crear nuevas alianzas con prob 1/8 hacia ocho vecinos
                for di in [-1, 0, 1]:
                    for dj in [-1, 0, 1]:
                        if di == 0 and dj == 0:
                            continue
                        vi, vj = i + di, j + dj
                        if 0 <= vi < n and 0 <= vj < n:
                            if (vi, vj) not in self.alianzas[(i, j)]:
                                if self.rng.random() < self.prob_creacion_alianza:
                                    self.alianzas[(i, j)][(vi, vj)] = gen

    def contar_vecinos_con_alianzas(self):
        vecinos = np.zeros_like(self.grid, dtype=int)
        # iterar sobre claves que tienen alianzas (mejor que recorrer todo)
        for (i, j), mapa in self.alianzas.items():
            s = 0
            for (vi, vj) in mapa.keys():
                s += int(self.grid[vi, vj])
            vecinos[i, j] = s
        return vecinos

    # ---------------- Reglas del artículo (exactas) ----------------
    def _init_p1_p2(self):
        if self.p1_arr is None:
            arr = self.rng.normal(loc=self.mu_p1, scale=self.sigma_p1, size=(self.tamano, self.tamano))
            self.p1_arr = np.clip(arr, 0.0, 1.0)
        if self.p2_arr is None:
            self.p2_arr = self.rng.uniform(0.0, self.r_p2, size=(self.tamano, self.tamano))

    def aplicar_reglas_articulo(self, vecinos, fuente_vecindad=None):
        """
        Implementación de las reglas del artículo (Drivers of AI innovation...).
        - Si tipo_vecindad != 'dinamica_alianzas' la fórmula usa Von-Neumann N(t) y M=4 como en el artículo.
        - Si tipo_vecindad == 'dinamica_alianzas' usamos los vecinos contados por alianzas (N) y M=8
          (adaptación necesaria para integrar alianzas con la regla del artículo).
        - p = e * p1 + p2 * (N / M)
        - si p > p0 y estado=0 -> adopta (0->1). Si estado=1 -> permanece 1.
        """
        self._init_p1_p2()
        g = self.grid
        new = np.copy(g)
        n = self.tamano

        # determinar M dependiendo de la fuente de vecindad
        if fuente_vecindad == 'alianzas':
            M = 8  # máximo de alianzas en vecindad 3x3
        else:
            # artículo usa Von-Neumann (M=4)
            M = 4

        e = float(self.e_entorno)
        p0 = float(self.p0)

        # vectorizado por celdas (pero loop para decisión p > p0)
        for i in range(n):
            for j in range(n):
                if g[i, j] == 0:
                    N = int(vecinos[i, j])
                    p1 = float(self.p1_arr[i, j])
                    p2 = float(self.p2_arr[i, j])
                    p = e * p1 + p2 * (N / float(M))
                    if p > p0:
                        new[i, j] = 1
                else:
                    # en el artículo, si está en 1 permanece 1 (no hay 1->0)
                    new[i, j] = 1
        return new

    # ---------------- Siguiente generación (integrando todo) ----------------
    def siguiente_generacion(self):
        """
        1) Si estamos en dinamica_alianzas: actualizar alianzas y contar vecinos solo por alianzas.
        2) Si tipo_regla=='articulo' se aplican las reglas del paper (usando Von-Neumann o alianzas).
        3) Si tipo_regla=='conway' aplica las reglas clásicas (según tipo_vecindad).
        """
        # elección de conteo
        if self.tipo_vecindad == 'dinamica_alianzas':
            # actualizar alianzas PRIMERO (según taller) y contar aliados activos
            self.actualizar_alianzas()
            vecinos = self.contar_vecinos_con_alianzas()
            fuente = 'alianzas'
        else:
            fuente = None
            if self.tipo_vecindad == 'moore':
                vecinos = self.contar_vecinos_moore()
            elif self.tipo_vecindad == 'von_neumann':
                vecinos = self.contar_vecinos_von_neumann()
            elif self.tipo_vecindad == 'custom5':
                vecinos = self.contar_vecinos_custom5()
            else:
                vecinos = self.contar_vecinos_moore()

        # aplicar reglas
        if self.tipo_regla.lower() == 'conway':
            # reglas clásicas pero usando el conteo seleccionado
            sobrevive = (self.grid == 1) & ((vecinos == 2) | (vecinos == 3))
            nace = (self.grid == 0) & (vecinos == 3)
            self.grid = np.where(sobrevive | nace, 1, 0)
        else:
            # reglas del artículo (exactas). Si fuente es None, forzamos Von-Neumann dentro de la función
            # Nota: aplicar_reglas_articulo espera el "vecinos" acorde; en caso de usar regla_articulo
            # pero no usar von_neumann como tipo_vecindad, se asume que vecinos provienen de von_neumann
            # (para fidelidad al artículo). Sin embargo aquí respetamos la elección:
            self.grid = self.aplicar_reglas_articulo(vecinos, fuente_vecindad='alianzas' if fuente == 'alianzas' else None)

        # aplicar bordes y avanzar generación
        self.aplicar_bordes()
        self.generacion += 1
        # guardar estadística de vivas
        self.hist_vivas.append(int(np.sum(self.grid)))

    # ---------------- Estadísticas ----------------
    def obtener_estadisticas(self):
        vivas = int(np.sum(self.grid))
        total = self.tamano * self.tamano
        densidad = float(vivas) / float(total)
        stats = {
            'generacion': int(self.generacion),
            'vivas': int(vivas),
            'muertas': int(total - vivas),
            'densidad': float(densidad),
        }
        if self.tipo_vecindad == 'dinamica_alianzas':
            total_alianzas = sum(len(a) for a in self.alianzas.values())
            promedio_alianzas = float(total_alianzas) / float(total) if total > 0 else 0.0
            stats['alianzas_totales'] = int(total_alianzas)
            stats['promedio_alianzas'] = float(promedio_alianzas)
        return stats

    def exportar_estadisticas_csv(self, ruta=None):
        if ruta is None:
            ruta = f'estadisticas_gen{self.generacion}_{int(time.time())}.csv'
        with open(ruta, 'w') as f:
            f.write('generacion,vivas\n')
            for i, v in enumerate(self.hist_vivas):
                f.write(f'{i},{v}\n')
        return os.path.abspath(ruta)

# ---------------- Visualizador & UI ----------------
class Visualizador:
    def __init__(self, juego: JuegoDeLaVida):
        self.juego = juego

        # figura moderada y centrada
        self.fig, self.ax = plt.subplots(figsize=(6, 6))
        plt.subplots_adjust(bottom=0.25)

        # intentar centrar (funciona en la mayoría de entornos de escritorio)
        mngr = plt.get_current_fig_manager()
        try:
            screen_w = mngr.window.winfo_screenwidth()
            screen_h = mngr.window.winfo_screenheight()
            win_w, win_h = 800, 800
            pos_x = int((screen_w - win_w) / 2)
            pos_y = int((screen_h - win_h) / 2)
            mngr.window.wm_geometry(f"{win_w}x{win_h}+{pos_x}+{pos_y}")
        except Exception:
            pass

        self.im = self.ax.imshow(self.juego.grid, cmap='binary', interpolation='nearest')
        self.ax.set_title(self._titulo(), fontsize=12)
        self.ax.axis('off')

        self.anim = None
        self.drag_activo = False
        self.crear_controles()

        # eventos para dibujo
        self.fig.canvas.mpl_connect('button_press_event', self.on_click)
        self.fig.canvas.mpl_connect('motion_notify_event', self.on_drag)
        self.fig.canvas.mpl_connect('button_release_event', lambda e: setattr(self, 'drag_activo', False))

    def _titulo(self):
        return (f'Gen: {self.juego.generacion} | Borde: {self.juego.tipo_borde} | '
                f'Vecindad: {self.juego.tipo_vecindad} | Regla: {self.juego.tipo_regla}')

    def crear_controles(self):
        ax_iniciar = plt.axes([0.03, 0.06, 0.12, 0.05])
        ax_pausar = plt.axes([0.17, 0.06, 0.12, 0.05])
        ax_aleatorio = plt.axes([0.31, 0.06, 0.14, 0.05])
        ax_limpiar = plt.axes([0.47, 0.06, 0.12, 0.05])
        ax_borde = plt.axes([0.61, 0.06, 0.12, 0.05])
        ax_vecindad = plt.axes([0.75, 0.06, 0.14, 0.05])
        ax_regla = plt.axes([0.03, 0.01, 0.14, 0.045])
        ax_export = plt.axes([0.19, 0.01, 0.14, 0.045])
        ax_snap = plt.axes([0.35, 0.01, 0.12, 0.045])
        ax_salir = plt.axes([0.49, 0.01, 0.12, 0.045])

        self.btn_iniciar = Button(ax_iniciar, 'Iniciar')
        self.btn_pausar = Button(ax_pausar, 'Pausar')
        self.btn_aleatorio = Button(ax_aleatorio, 'Aleatorio')
        self.btn_limpiar = Button(ax_limpiar, 'Limpiar')
        self.btn_borde = Button(ax_borde, f'Borde: {self.juego.tipo_borde}')
        self.btn_vecindad = Button(ax_vecindad, f'Vecindad: {self.juego.tipo_vecindad}')
        self.btn_regla = Button(ax_regla, f'Regla: {self.juego.tipo_regla}')
        self.btn_export = Button(ax_export, 'Exportar Estadísticas')
        self.btn_snap = Button(ax_snap, 'tomar foto')
        self.btn_salir = Button(ax_salir, 'Salir')

        self.btn_iniciar.on_clicked(self.iniciar)
        self.btn_pausar.on_clicked(self.pausar)
        self.btn_aleatorio.on_clicked(self.reset)
        self.btn_limpiar.on_clicked(self.limpiar)
        self.btn_borde.on_clicked(self.cambiar_borde)
        self.btn_vecindad.on_clicked(self.cambiar_vecindad)
        self.btn_regla.on_clicked(self.cambiar_regla)
        self.btn_export.on_clicked(self.exportar_stats)
        self.btn_snap.on_clicked(self.hacer_snapshot)
        self.btn_salir.on_clicked(lambda e: plt.close('all'))

    def actualizar_visualizacion(self):
        self.im.set_data(self.juego.grid)
        self.ax.set_title(self._titulo(), fontsize=12)
        self.fig.canvas.draw_idle()

    def reiniciar_animacion(self):
        if self.anim:
            try:
                self.anim.event_source.stop()
            except Exception:
                pass

        def actualizar(frame):
            if self.juego.corriendo:
                self.juego.siguiente_generacion()
                self.actualizar_visualizacion()
            return [self.im]

        self.anim = FuncAnimation(self.fig, actualizar, interval=120, blit=False)
        plt.show()

    def iniciar(self, event):
        self.juego.corriendo = True
        self.reiniciar_animacion()

    def pausar(self, event):
        self.juego.corriendo = False

    def reset(self, event):
        self.juego.inicializar_aleatorio(densidad=0.25)
        self.actualizar_visualizacion()

    def limpiar(self, event):
        self.juego.grid = np.zeros((self.juego.tamano, self.juego.tamano), dtype=int)
        self.juego.generacion = 0
        self.juego.alianzas = {}
        self.juego.hist_vivas = []
        self.juego.p1_arr = None
        self.juego.p2_arr = None
        self.actualizar_visualizacion()

    def cambiar_borde(self, event):
        tipos = ['muerto', 'vivo', 'patron']
        i = tipos.index(self.juego.tipo_borde)
        self.juego.tipo_borde = tipos[(i + 1) % len(tipos)]
        self.btn_borde.label.set_text(f'Borde: {self.juego.tipo_borde}')
        self.juego.aplicar_bordes()
        self.actualizar_visualizacion()

    def cambiar_vecindad(self, event):
        tipos = ['moore', 'von_neumann', 'custom5', 'dinamica_alianzas']
        i = tipos.index(self.juego.tipo_vecindad)
        self.juego.tipo_vecindad = tipos[(i + 1) % len(tipos)]
        # si activamos dinamica_alianzas reiniciar alianzas
        if self.juego.tipo_vecindad == 'dinamica_alianzas':
            self.juego.alianzas = {}
        self.btn_vecindad.label.set_text(f'Vecindad: {self.juego.tipo_vecindad}')
        self.actualizar_visualizacion()

    def cambiar_regla(self, event):
        tipos = ['conway', 'articulo']
        i = tipos.index(self.juego.tipo_regla)
        self.juego.tipo_regla = tipos[(i + 1) % len(tipos)]
        # Si el usuario selecciona 'articulo' forzamos Von-Neumann por fidelidad al paper
        # (pero permitimos dinamica_alianzas: en ese caso usamos alianzas como N and M=8)
        if self.juego.tipo_regla == 'articulo' and self.juego.tipo_vecindad != 'dinamica_alianzas':
            self.juego.tipo_vecindad = 'von_neumann'
            self.btn_vecindad.label.set_text(f'Vecindad: {self.juego.tipo_vecindad}')
        self.btn_regla.label.set_text(f'Regla: {self.juego.tipo_regla}')
        self.actualizar_visualizacion()

    def exportar_stats(self, event):
        ruta = self.juego.exportar_estadisticas_csv()
        print(f'Estadísticas exportadas a: {ruta}')

    def hacer_snapshot(self, event):
        # Guarda snapshot PNG con la generación en el nombre
        ruta = f'snapshot_gen{self.juego.generacion}_{int(time.time())}.png'
        self.fig.savefig(ruta, dpi=150, bbox_inches='tight')
        print(f'Snapshot guardado en: {os.path.abspath(ruta)}')

    # dibujo con ratón
    def on_click(self, event):
        if event.inaxes == self.ax and event.xdata is not None and event.ydata is not None:
            x, y = int(event.ydata), int(event.xdata)
            if 0 <= x < self.juego.tamano and 0 <= y < self.juego.tamano:
                self.juego.grid[x, y] = 1 - self.juego.grid[x, y]
                self.actualizar_visualizacion()
                self.drag_activo = True

    def on_drag(self, event):
        if self.drag_activo and event.inaxes == self.ax and event.xdata is not None and event.ydata is not None:
            x, y = int(event.ydata), int(event.xdata)
            if 0 <= x < self.juego.tamano and 0 <= y < self.juego.tamano:
                self.juego.grid[x, y] = 1
                self.actualizar_visualizacion()


# ---------------- Ejecución directa ----------------
if __name__ == "__main__":
    print("\nJUEGO DE LA VIDA - Taller (vecindades + alianzas dinámicas + reglas del artículo)\n")
    juego = JuegoDeLaVida(tamano=80, seed=42)
    juego.inicializar_aleatorio(densidad=0.22, seed=42)
    visualizador = Visualizador(juego)
    visualizador.reiniciar_animacion()
