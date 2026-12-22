"""The searchable list of every option and its full explanation.

Model/view earns its keep here: the same table model feeds the view and the sort/filter proxy,
so search is one line instead of a hand-rolled loop over a widget tree.
"""

from __future__ import annotations

from PySide6.QtCore import QAbstractTableModel, QModelIndex, QObject, QPersistentModelIndex, QSortFilterProxyModel, Qt
from PySide6.QtWidgets import QDialog, QLabel, QLineEdit, QSplitter, QTableView, QTextEdit, QVBoxLayout, QWidget

from ..fields import SECTIONS, Option

#: The invalid index Qt passes as the default parent (a module constant: ruff forbids calls in defaults).
_NO_INDEX = QModelIndex()


class OptionTableModel(QAbstractTableModel):
    """Every option as a two-column table (label, config path), with the option itself as a role."""

    #: The role that returns the :class:`Option` behind a row (the proxy reads it to filter).
    OPTION_ROLE = Qt.ItemDataRole.UserRole
    HEADERS = ("Option", "Config path")

    def __init__(self, options: tuple[Option, ...], parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._options = options

    def rowCount(self, parent: QModelIndex | QPersistentModelIndex = _NO_INDEX) -> int:
        return 0 if parent.isValid() else len(self._options)

    def columnCount(self, parent: QModelIndex | QPersistentModelIndex = _NO_INDEX) -> int:
        return 0 if parent.isValid() else len(self.HEADERS)

    def data(self, index: QModelIndex | QPersistentModelIndex, role: int = Qt.ItemDataRole.DisplayRole) -> object:
        if not index.isValid():
            return None
        option = self._options[index.row()]
        if role == Qt.ItemDataRole.DisplayRole:
            return option.label if index.column() == 0 else option.path
        if role == self.OPTION_ROLE:
            return option
        return None

    def headerData(self, section: int, orientation: Qt.Orientation, role: int = Qt.ItemDataRole.DisplayRole) -> object:
        if role == Qt.ItemDataRole.DisplayRole and orientation == Qt.Orientation.Horizontal:
            return self.HEADERS[section]
        return None

    def option(self, row: int) -> Option:
        """The option shown in ``row``."""
        return self._options[row]


class OptionFilterProxy(QSortFilterProxyModel):
    """Keep the options whose path, label or explanation contains the search text."""

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._needle = ""

    def set_needle(self, text: str) -> None:
        """Filter on ``text`` (case-insensitive; an empty text keeps everything)."""
        # The Qt 6.9+ protocol: announce the change, update the filter state, then apply it
        # (invalidateFilter/invalidateRowsFilter are deprecated in Qt 6.10 and 6.12).
        self.beginFilterChange()
        self._needle = text.strip().lower()
        self.endFilterChange(QSortFilterProxyModel.Direction.Rows)

    def filterAcceptsRow(self, source_row: int, _source_parent: QModelIndex | QPersistentModelIndex) -> bool:
        if not self._needle:
            return True
        model = self.sourceModel()
        if not isinstance(model, OptionTableModel):
            return True
        option = model.option(source_row)
        return self._needle in f"{option.path} {option.label} {option.what}".lower()


class ReferenceDialog(QDialog):
    """A searchable table of every option with its what / why / when."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("autoclip - all options")
        self.resize(900, 620)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Every option of the config file, with what it does, why you would change it and when."))
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search")
        layout.addWidget(self.search)
        splitter = QSplitter(Qt.Orientation.Vertical)
        self.model = OptionTableModel(tuple(option for section in SECTIONS for option in section.options))
        self.proxy = OptionFilterProxy(self)
        self.proxy.setSourceModel(self.model)
        self.table = QTableView()
        self.table.setModel(self.proxy)
        self.table.setSelectionBehavior(QTableView.SelectionBehavior.SelectRows)
        self.table.setSortingEnabled(False)
        self.text = QTextEdit()
        self.text.setReadOnly(True)
        splitter.addWidget(self.table)
        splitter.addWidget(self.text)
        layout.addWidget(splitter, 1)
        self.search.textChanged.connect(self.proxy.set_needle)
        selection = self.table.selectionModel()
        if selection is not None:
            selection.currentRowChanged.connect(self._show)

    def _show(self, current: QModelIndex, _previous: QModelIndex) -> None:
        """Show the explanation of the selected option."""
        if not current.isValid():
            self.text.clear()
            return
        option = self.model.option(self.proxy.mapToSource(current).row())
        self.text.setPlainText(f"{option.label}  ({option.path})\n\nWHAT\n{option.what}\n\nWHY\n{option.why}\n\nWHEN\n{option.when}\n")
