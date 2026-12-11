-- Только в p5_final_demo, запускать блоками; индекс создаётся один раз.
USE p5_final_demo;
SHOW CREATE TABLE orders;
SHOW INDEX FROM orders;
SELECT o.order_id, o.customer_id
FROM orders o
LEFT JOIN customers c ON c.customer_id = o.customer_id
WHERE o.customer_id IS NOT NULL
  AND c.customer_id IS NULL;
CHECK TABLE orders;
EXPLAIN
SELECT order_id, order_date, amount
FROM orders
WHERE status = 'paid'
  AND order_date >= '2026-02-01'
  AND order_date < '2026-02-08'
ORDER BY order_id;
SELECT order_id, order_date, amount
FROM orders
WHERE status = 'paid'
  AND order_date >= '2026-02-01'
  AND order_date < '2026-02-08'
ORDER BY order_id;
CREATE INDEX idx_orders_status_date ON orders(status, order_date);
SHOW INDEX FROM orders;
EXPLAIN
SELECT order_id, order_date, amount
FROM orders
WHERE status = 'paid'
  AND order_date >= '2026-02-01'
  AND order_date < '2026-02-08'
ORDER BY order_id;
SELECT order_id, order_date, amount
FROM orders
WHERE status = 'paid'
  AND order_date >= '2026-02-01'
  AND order_date < '2026-02-08'
ORDER BY order_id;
