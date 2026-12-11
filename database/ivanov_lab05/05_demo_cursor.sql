-- Необязательный пример; до инцидента суммы 4300/0, после восстановления 4250/0.
USE p5_final_demo;
DROP PROCEDURE IF EXISTS demo_sum_first_two;
DELIMITER $$
CREATE PROCEDURE demo_sum_first_two(IN p_max_id INT)
BEGIN
    DECLARE done BOOLEAN DEFAULT FALSE;
    DECLARE v_amount DECIMAL(12,2);
    DECLARE v_sum DECIMAL(16,2) DEFAULT 0;
    DECLARE cur CURSOR FOR
        SELECT amount FROM orders
        WHERE order_id <= p_max_id ORDER BY order_id;
    DECLARE CONTINUE HANDLER FOR NOT FOUND SET done = TRUE;
    OPEN cur;
    read_loop: LOOP
        FETCH cur INTO v_amount;
        IF done THEN LEAVE read_loop; END IF;
        SET v_sum = v_sum + v_amount;
    END LOOP;
    CLOSE cur;
    SELECT v_sum AS total_amount;
END$$
DELIMITER ;
CALL demo_sum_first_two(2);
CALL demo_sum_first_two(0);
SELECT COALESCE(SUM(amount),0) AS total_amount
FROM orders WHERE order_id <= 2;
