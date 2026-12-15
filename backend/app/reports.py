"""CSV and PDF report generation."""
import io, datetime as dt, pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer

COLS = [("name", "Product"), ("current_price", "Current $"), ("recommended_price", "Recommended $"), ("change_pct", "Change %"),
        ("demand_change_pct", "Demand Δ %"), ("revenue_30d_current", "Rev 30d now"), ("revenue_30d_recommended", "Rev 30d rec."),
        ("stock", "Stock"), ("stock_status", "Stock status")]

def _rows(rows): return [r for r in rows if r.get("recommended_price")]

def csv_report(rows) -> bytes:
    df = pd.DataFrame(_rows(rows)); 
    if df.empty: raise ValueError("No recommendations to export. Train the models first.")
    return df[[k for k, _ in COLS]].rename(columns=dict(COLS)).round(2).to_csv(index=False).encode()

def pdf_report(rows, kpis, model) -> bytes:
    rows = _rows(rows)
    if not rows: raise ValueError("No recommendations to export. Train the models first.")
    buf, st = io.BytesIO(), getSampleStyleSheet()
    doc = SimpleDocTemplate(buf, pagesize=landscape(A4), leftMargin=24, rightMargin=24, topMargin=24, bottomMargin=24)
    f = lambda v, k: (f"{v:,.2f}" if isinstance(v, float) else str(v))
    el = [Paragraph("PricePulse - Pricing Recommendation Report", st["Title"]),
          Paragraph(f"Generated {dt.datetime.now():%Y-%m-%d %H:%M}. Total revenue (history): {kpis['total_revenue']:,.0f}; "
                    f"products: {kpis['total_products']}; avg selling price: {kpis['avg_selling_price']:.2f}.", st["Normal"]),
          Paragraph(f"Best demand model: {model['best']} - " + ", ".join(f"{k}: MAE {v['MAE']:.2f}, RMSE {v['RMSE']:.2f}, R2 {v['R2']:.3f}"
                    for k, v in model["metrics"].items()), st["Normal"]), Spacer(1, 10)]
    data = [[h for _, h in COLS]] + [[f(r.get(k), k) for k, _ in COLS] for r in rows]
    t = Table(data, repeatRows=1); t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f4c5c")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), .25, colors.grey), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef4f5")])]))
    el += [t, Spacer(1, 10), Paragraph("Notes: Recommendations are model estimates, not guarantees. Competitor prices are SIMULATED unless "
           "the uploaded data marks them as real. Revenue figures are 30-day projections capped by current stock.", st["Italic"])]
    doc.build(el); return buf.getvalue()
