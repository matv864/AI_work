-- Только отдельная демонстрационная база p4_transactions_demo.
-- При ПОВТОРНОМ запуске таблицы учебной базы пересоздаются!
-- Никогда не запускать это на своей семестровой БД.
CREATE DATABASE IF NOT EXISTS p4_transactions_demo CHARACTER SET utf8mb4;
USE p4_transactions_demo;
SET SESSION autocommit=1;
DROP TABLE IF EXISTS project_events;
DROP TABLE IF EXISTS projects;
DROP TABLE IF EXISTS students;
CREATE TABLE students (
 id INT PRIMARY KEY,
 name VARCHAR(100) NOT NULL
) ENGINE=InnoDB;
CREATE TABLE projects (
 id INT PRIMARY KEY,
 title VARCHAR(150) NOT NULL,
 student_id INT NOT NULL,
 FOREIGN KEY (student_id) REFERENCES students(id)
) ENGINE=InnoDB;
CREATE TABLE project_events (
 id INT PRIMARY KEY AUTO_INCREMENT,
 project_id INT NOT NULL,
 event_type VARCHAR(30) NOT NULL,
 comment_text VARCHAR(200) NOT NULL,
 FOREIGN KEY (project_id) REFERENCES projects(id)
) ENGINE=InnoDB;
INSERT INTO students VALUES (1,'Аня'),(2,'Борис'),(3,'Вера');
INSERT INTO projects VALUES
 (101,'Распознавание изображений',1),
 (102,'Анализ погоды',2),
 (103,'Классификация текстов',3);
SELECT * FROM students ORDER BY id;
SELECT * FROM projects ORDER BY id;
SELECT * FROM project_events ORDER BY id; -- пусто
