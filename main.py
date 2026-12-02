
import numpy as np
from grid import GridWidget, get_density_grid
from dose_view import DoseResultsPanel, SimulationWorker
from physics import simulate_beam
from data_dictionary import MaterialDB
from beamUI import BeamControlsPanel
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QSpinBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Material Grid Painter")

        # Example grid and material colors 
        material_grid = np.ones((100, 100), dtype=int)
        material_grid[0:5, :] = 0
        material_grid[40:60, 40:60] = 2

        self.color_map: dict[int, tuple[int, int, int]] = {
            0: (180, 220, 255),   # Air: 
            1: (235, 195, 120),   # Adipose Tissue: 
            2: (245, 240, 220),   # Bone: 
            3: (190, 45, 55),     # Blood: 
            4: (215, 175, 190),   # Brain:
            5: (230, 165, 155),   # Breast: 
            6: (145, 175, 205),   # Lung: 
            7: (175, 75, 70),     # Skeletal Muscle: 
            8: (220, 140, 130),   # Tissue: 
            9: (195, 145, 185),   # Ovary: 
            10: (165, 195, 175),  # Testis: 
            11: (225, 180, 145),  # Skin: 
        }

        self.material_names: dict[int, str] = {
            0: "Air (ID 0)",
            1: "Adipose Tissue (ID 1)",
            2: "Bone (ID 2)",
            3: "Blood (ID 3)",
            4: "Brain (ID 4)",
            5: "Breast (ID 5)",
            6: "Lung (ID 6)",
            7: "Skeletal Muscle (ID 7)",
            8: "Tissue (ID 8)",
            9: "Ovary (ID 9)",
            10: "Testis (ID 10)",
            11: "Skin (ID 11)",
        }

        self.canvas = GridWidget(material_grid, self.color_map)

        material_combo = QComboBox()
        for mat_id, label in self.material_names.items():
            material_combo.addItem(label, mat_id)
        material_combo.setCurrentIndex(2)
        self.canvas.set_active_material(2)
        material_combo.currentIndexChanged.connect(
            lambda idx: self.canvas.set_active_material(material_combo.itemData(idx))
        )

        radius_spin = QSpinBox()
        radius_spin.setRange(0, 25)
        radius_spin.setValue(1)
        radius_spin.valueChanged.connect(self.canvas.set_brush_radius)

        controls = QHBoxLayout()
        controls.addWidget(QLabel("Material:"))
        controls.addWidget(material_combo)
        controls.addWidget(QLabel("Brush Radius:"))
        controls.addWidget(radius_spin)
        controls.addStretch()

        self.beam_controls = BeamControlsPanel(self)
        self.status_label = QLabel("Ready", self)
        self.beam_controls.run_button.clicked.connect(self.on_run_simulation)

        main_layout = QVBoxLayout()
        main_layout.addLayout(controls)
        main_layout.addWidget(self.beam_controls)
        main_layout.addWidget(self.canvas, stretch=1)
        main_layout.addWidget(self.status_label)

        container = QWidget(self)
        container.setLayout(main_layout)
        self.setCentralWidget(container)

        self.dose_panel = DoseResultsPanel()
        self._worker = None

    def on_run_simulation(self):
        beam_type, energy_mev = self.beam_controls.get_beam_config()
        self.status_label.setText(f"Running {beam_type} beam at {energy_mev:.2f} MeV...")
        self.beam_controls.run_button.setEnabled(False)
        self._run_grid = self.canvas.material_grid.copy()   # copy so painting can't change it mid-run
        self._worker = SimulationWorker(
        simulate_beam, self._run_grid, MaterialDB,     # your material database dict
        dx=0.1, dy=0.1, n_histories=5000, beam_energy_mev=energy_mev,
        )
        self._worker.result_ready.connect(self._on_sim_done)
        self._worker.failed.connect(self._on_sim_failed)
        self._worker.start()

    def _on_sim_done(self, dose):
        self.dose_panel.set_results(
        dose, self._run_grid, 0.1, 0.1, self.color_map, self.material_names,
        density_grid=get_density_grid(self._run_grid, MaterialDB),
        )
        self.dose_panel.show()
        self.dose_panel.raise_()
        self.beam_controls.run_button.setEnabled(True)
        self.status_label.setText("Done")

    def _on_sim_failed(self, tb):
        self.beam_controls.run_button.setEnabled(True)
        self.status_label.setText("Simulation failed (see console)")
        print(tb)



if __name__ == "__main__":
    app = QApplication([])
    window = MainWindow()
    window.show()
    app.exec()