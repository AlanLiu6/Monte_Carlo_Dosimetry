from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


class BeamControlsPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)

        # Beam type selector: Photon or Electron
        self.beam_type_combo = QComboBox(self)
        self.beam_type_combo.addItem("Photon", userData="photon")
        self.beam_type_combo.addItem("Electron", userData="electron")

        # Initial beam energy in MeV
        self.energy_spin = QDoubleSpinBox(self)
        self.energy_spin.setRange(0.01, 50.0)
        self.energy_spin.setDecimals(2)
        self.energy_spin.setSingleStep(0.5)
        self.energy_spin.setSuffix(" MeV")
        self.energy_spin.setValue(6.00)

        self.run_button = QPushButton("Run Simulation", self)

        layout = QHBoxLayout(self)
        layout.addWidget(QLabel("Beam Type:", self))
        layout.addWidget(self.beam_type_combo)
        layout.addSpacing(12)
        layout.addWidget(QLabel("Initial Energy:", self))
        layout.addWidget(self.energy_spin)
        layout.addSpacing(12)
        layout.addWidget(self.run_button)
        layout.addStretch()

    def get_beam_config(self) -> tuple[str, float]:
        beam_type = self.beam_type_combo.currentData()
        energy_mev = float(self.energy_spin.value())
        return beam_type, energy_mev