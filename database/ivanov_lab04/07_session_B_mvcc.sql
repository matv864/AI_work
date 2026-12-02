-- ПО ШАГАМ после первого SELECT сессии А.
USE p4_transactions_demo;
START TRANSACTION;
UPDATE projects SET student_id=1 WHERE id=103;
COMMIT;
SELECT student_id FROM projects WHERE id=103; -- 1
-- ПАУЗА: А повторяет SELECT, потом COMMIT и новый SELECT.
-- ПОСЛЕ окончания А возвращаем исходное значение:
START TRANSACTION;
UPDATE projects SET student_id=3 WHERE id=103;
COMMIT;
