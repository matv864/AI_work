-- ВНИМАНИЕ: не запускать целиком. Сначала сделать дамп и восстановить его в p5_final_backup по Word, стр. 6.
USE p5_final_demo;
SELECT c.order_id, c.amount AS current_amount,
       b.amount AS backup_amount
FROM p5_final_demo.orders c
JOIN p5_final_backup.orders b ON b.order_id = c.order_id
WHERE c.order_id IN (1, 2)
ORDER BY c.order_id;
-- Две исходные суммы должны быть 2500 и 1800 в обеих схемах. Иначе остановитесь.
-- Выполнить только после подтверждения исходных значений:
SELECT order_id, amount FROM orders
WHERE order_id IN (1, 2) ORDER BY order_id;
START TRANSACTION;
UPDATE orders SET amount = 1750.00 WHERE order_id = 2;
COMMIT;
START TRANSACTION;
UPDATE orders SET amount = 250.00 WHERE order_id = 1;
COMMIT;
SELECT order_id, amount FROM orders
WHERE order_id IN (1, 2) ORDER BY order_id;
SELECT c.order_id, c.amount AS current_amount,
       b.amount AS backup_amount
FROM p5_final_demo.orders c
JOIN p5_final_backup.orders b ON b.order_id = c.order_id
WHERE c.order_id IN (1, 2)
ORDER BY c.order_id;
START TRANSACTION;
UPDATE p5_final_demo.orders c
JOIN p5_final_backup.orders b ON b.order_id = c.order_id
SET c.amount = b.amount
WHERE c.order_id = 1
  AND c.amount = 250.00 AND b.amount = 2500.00;
SELECT ROW_COUNT() AS changed_rows;
SELECT order_id, amount FROM p5_final_demo.orders
WHERE order_id IN (1, 2) ORDER BY order_id;
-- Если changed_rows = 1 и суммы 2500/1750, выполнить COMMIT; иначе ROLLBACK.
-- COMMIT;
-- ROLLBACK;
-- После выбранного завершения:
SELECT order_id, amount FROM p5_final_demo.orders WHERE order_id IN (1,2) ORDER BY order_id;
