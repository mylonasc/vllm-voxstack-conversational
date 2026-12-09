import React, { useMemo, useState } from "react";

/**
 * Sortable + filterable table.
 *
 * columns: [{ key, label, numeric? }]
 * rows: [{ key: value, ... }] — values are display strings; numeric columns
 * are compared by their leading number (parseFloat) with a string fallback.
 */
function cellNumber(value) {
  if (value === null || value === undefined) return null;
  const match = String(value).replace(",", ".").match(/-?\d+(\.\d+)?/);
  return match ? parseFloat(match[0]) : null;
}

export default function FilterTable({ columns, rows, placeholder }) {
  const [query, setQuery] = useState("");
  const [sortKey, setSortKey] = useState(null);
  const [sortDir, setSortDir] = useState(1);

  const visible = useMemo(() => {
    const q = query.trim().toLowerCase();
    let out = rows;
    if (q) {
      out = rows.filter((row) =>
        columns.some((col) =>
          String(row[col.key] ?? "")
            .toLowerCase()
            .includes(q)
        )
      );
    }
    if (sortKey) {
      const col = columns.find((c) => c.key === sortKey);
      const numeric = Boolean(col && col.numeric);
      out = [...out].sort((a, b) => {
        if (numeric) {
          const x = cellNumber(a[sortKey]);
          const y = cellNumber(b[sortKey]);
          if (x === null && y === null) return 0;
          if (x === null) return 1;
          if (y === null) return -1;
          return (x - y) * sortDir;
        }
        return (
          String(a[sortKey] ?? "").localeCompare(
            String(b[sortKey] ?? "")
          ) * sortDir
        );
      });
    }
    return out;
  }, [rows, columns, query, sortKey, sortDir]);

  function toggleSort(key) {
    if (sortKey !== key) {
      setSortKey(key);
      setSortDir(1);
    } else if (sortDir === 1) {
      setSortDir(-1);
    } else {
      setSortKey(null);
      setSortDir(1);
    }
  }

  function arrow(key) {
    if (sortKey !== key) return " ↕";
    return sortDir === 1 ? " ▲" : " ▼";
  }

  return (
    <div>
      <div className="filter-table-toolbar">
        <input
          type="search"
          value={query}
          placeholder={placeholder || "Filter rows…"}
          onChange={(e) => setQuery(e.target.value)}
          aria-label="Filter table rows"
        />
        <span>
          {visible.length}/{rows.length}
        </span>
      </div>
      <table className="filter-table">
        <thead>
          <tr>
            {columns.map((col) => (
              <th
                key={col.key}
                className="sortable"
                onClick={() => toggleSort(col.key)}
                title="Click to sort"
              >
                {col.label}
                {arrow(col.key)}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {visible.map((row, i) => (
            <tr key={i}>
              {columns.map((col) => (
                <td key={col.key}>{row[col.key]}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
