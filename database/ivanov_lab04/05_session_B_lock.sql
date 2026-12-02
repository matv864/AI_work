-- Запускайте после SELECT ... FOR UPDATE в независимом соединении А.
USE p4_transactions_demo;
SELECT CONNECTION_ID() AS B_connection; -- отличный от А
START TRANSACTION;
UPDATE projects SET student_id=1 WHERE id=103; -- ждёт А
-- В А выполнить ROLLBACK. После ожидания обновление завершится.
SELECT ROW_COUNT() AS changed_rows;
ROLLBACK; -- итоговая БД останется неизменной
