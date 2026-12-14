-- Anonymized daily sales of the most frequently sold products in the current year.
-- Run with: sqlcmd -v FACTOR=<private scale> TOPN=50 -i ml/extract.sql
SET NOCOUNT ON;

WITH base AS (
    SELECT d.Cd_Prod, CAST(v.FecMov AS date) AS sale_date, d.Cant
    FROM dbo.Venta v
    JOIN dbo.VentaDet d ON d.RucE = v.RucE AND d.Cd_Vta = v.Cd_Vta
    WHERE v.FecMov >= DATEFROMPARTS(YEAR(GETDATE()), 1, 1)
      AND ISNULL(v.IB_Anulado, 0) = 0
      AND v.Cd_TD <> '07'  -- credit notes are returns, not sales
      AND d.Cd_Prod IS NOT NULL
),
top_products AS (
    SELECT TOP ($(TOPN)) Cd_Prod,
           ROW_NUMBER() OVER (ORDER BY COUNT(DISTINCT sale_date) DESC, Cd_Prod) AS rk
    FROM base
    GROUP BY Cd_Prod
    ORDER BY rk
)
SELECT CONVERT(char(10), b.sale_date, 23),
       'product_' + RIGHT('0' + CAST(t.rk AS varchar(3)), 2),
       CAST(ROUND(SUM(b.Cant) * $(FACTOR), 0) AS int)
FROM base b
JOIN top_products t ON t.Cd_Prod = b.Cd_Prod
GROUP BY b.sale_date, t.rk
ORDER BY b.sale_date, t.rk;
