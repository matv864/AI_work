-- После нового 01_setup, запуск по шагам с независимой сессией Б.
USE p4_transactions_demo;
SET SESSION TRANSACTION ISOLATION LEVEL REPEATABLE READ;
START TRANSACTION;
SELECT student_id FROM projects WHERE id=103; -- 3: снимок установлен
-- Б в 07_session_B_mvcc выполняет UPDATE ... COMMIT.
SELECT student_id FROM projects WHERE id=103; -- в А по-прежнему 3
COMMIT;
SELECT student_id FROM projects WHERE id=103; -- теперь 1
-- После завершения этой проверки Б восстанавливает значение 3.
