-- MySQL dump 10.13  Distrib 26.10.0, for Linux (x86_64)
--
-- Host: localhost    Database: p2_student_demo
-- ------------------------------------------------------
-- Server version	26.10.0

/*!40101 SET @OLD_CHARACTER_SET_CLIENT=@@CHARACTER_SET_CLIENT */;
/*!40101 SET @OLD_CHARACTER_SET_RESULTS=@@CHARACTER_SET_RESULTS */;
/*!40101 SET @OLD_COLLATION_CONNECTION=@@COLLATION_CONNECTION */;
/*!50503 SET NAMES utf8mb4 */;
/*!40103 SET @OLD_TIME_ZONE=@@TIME_ZONE */;
/*!40103 SET TIME_ZONE='+00:00' */;
/*!40014 SET @OLD_UNIQUE_CHECKS=@@UNIQUE_CHECKS, UNIQUE_CHECKS=0 */;
/*!40014 SET @OLD_FOREIGN_KEY_CHECKS=@@FOREIGN_KEY_CHECKS, FOREIGN_KEY_CHECKS=0 */;
/*!40101 SET @OLD_SQL_MODE=@@SQL_MODE, SQL_MODE='NO_AUTO_VALUE_ON_ZERO' */;
/*!40111 SET @OLD_SQL_NOTES=@@SQL_NOTES, SQL_NOTES=0 */;

--
-- Table structure for table `games`
--

DROP TABLE IF EXISTS `games`;
/*!40101 SET @saved_cs_client     = @@character_set_client */;
/*!50503 SET character_set_client = utf8mb4 */;
CREATE TABLE `games` (
  `game_id` int NOT NULL,
  `player_id` int NOT NULL,
  `opponent_id` int NOT NULL,
  `start_id` int NOT NULL,
  `game_date` date NOT NULL,
  `player_order` varchar(6) NOT NULL,
  `result` varchar(4) NOT NULL,
  `time_control` varchar(12) NOT NULL,
  `player_rating` int NOT NULL,
  `opponent_rating` int NOT NULL,
  `venue` varchar(6) NOT NULL,
  `first_mistake_round` int DEFAULT NULL,
  `clock_left_sec` int DEFAULT NULL,
  PRIMARY KEY (`game_id`),
  KEY `player_id` (`player_id`),
  KEY `opponent_id` (`opponent_id`),
  KEY `start_id` (`start_id`),
  CONSTRAINT `games_ibfk_1` FOREIGN KEY (`player_id`) REFERENCES `players` (`player_id`),
  CONSTRAINT `games_ibfk_2` FOREIGN KEY (`opponent_id`) REFERENCES `opponents` (`opponent_id`),
  CONSTRAINT `games_ibfk_3` FOREIGN KEY (`start_id`) REFERENCES `starts` (`start_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;
/*!40101 SET character_set_client = @saved_cs_client */;

--
-- Dumping data for table `games`
--

LOCK TABLES `games` WRITE;
/*!40000 ALTER TABLE `games` DISABLE KEYS */;
INSERT INTO `games` VALUES (1,1,1,1,'2026-09-02','first','loss','blitz',1650,1720,'club',18,95),(2,1,1,1,'2026-09-05','second','win','regular',1655,1715,'club',NULL,NULL),(3,1,2,2,'2026-09-06','first','win','tournament',1660,1600,'club',NULL,NULL),(4,1,3,1,'2026-09-08','first','loss','blitz',1662,1810,'online',22,140),(5,1,4,3,'2026-09-09','second','draw','regular',1660,1680,'online',31,420),(6,1,5,4,'2026-09-11','second','loss','blitz',1658,1790,'online',18,60),(7,1,1,2,'2026-09-12','second','loss','tournament',1655,1725,'club',27,900),(8,1,6,5,'2026-09-14','first','win','regular',1650,1590,'club',NULL,NULL),(9,1,3,1,'2026-09-15','second','win','regular',1655,1800,'online',35,610),(10,1,2,3,'2026-09-17','first','draw','tournament',1660,1610,'club',40,1200),(11,1,4,1,'2026-09-18','first','loss','regular',1658,1690,'online',22,250),(12,1,5,4,'2026-09-20','first','win','blitz',1650,1770,'online',NULL,NULL),(13,1,1,1,'2026-09-21','first','loss','tournament',1655,1730,'club',29,1500),(14,1,6,2,'2026-09-23','first','win','blitz',1660,1580,'club',NULL,NULL),(15,1,3,4,'2026-09-24','second','loss','blitz',1662,1820,'online',18,45),(16,1,2,5,'2026-09-26','second','draw','regular',1660,1605,'club',33,380),(17,1,4,3,'2026-09-27','first','win','blitz',1665,1700,'online',NULL,NULL),(18,1,5,1,'2026-09-29','second','win','tournament',1670,1780,'online',NULL,NULL),(19,1,1,4,'2026-10-01','first','loss','regular',1668,1735,'club',22,210),(20,1,3,2,'2026-10-02','second','loss','regular',1665,1815,'online',25,280),(21,1,6,1,'2026-10-04','second','win','blitz',1660,1575,'club',NULL,NULL),(22,1,2,2,'2026-10-05','first','win','regular',1665,1615,'club',NULL,NULL),(23,1,4,5,'2026-10-06','second','loss','blitz',1668,1700,'online',22,150),(24,1,5,3,'2026-10-08','second','draw','tournament',1665,1785,'online',38,1100),(25,1,3,7,'2026-10-09','first','win','blitz',1660,1200,'online',4,170);
/*!40000 ALTER TABLE `games` ENABLE KEYS */;
UNLOCK TABLES;

--
-- Table structure for table `opponent_club`
--

DROP TABLE IF EXISTS `opponent_club`;
/*!40101 SET @saved_cs_client     = @@character_set_client */;
/*!50503 SET character_set_client = utf8mb4 */;
CREATE TABLE `opponent_club` (
  `record_id` int NOT NULL,
  `opponent_id` int NOT NULL,
  `club_name` varchar(40) NOT NULL,
  `club_rating` int DEFAULT NULL,
  `country` varchar(40) DEFAULT NULL,
  `city` varchar(40) DEFAULT NULL,
  PRIMARY KEY (`record_id`),
  UNIQUE KEY `opponent_id` (`opponent_id`,`club_name`),
  CONSTRAINT `opponent_club_ibfk_1` FOREIGN KEY (`opponent_id`) REFERENCES `opponents` (`opponent_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;
/*!40101 SET character_set_client = @saved_cs_client */;

--
-- Dumping data for table `opponent_club`
--

LOCK TABLES `opponent_club` WRITE;
/*!40000 ALTER TABLE `opponent_club` DISABLE KEYS */;
INSERT INTO `opponent_club` VALUES (1,1,'Хабаровцы',1480,'Россия','Хабаровск'),(2,2,'Хабаровцы',1390,'Россия','Хабаровск'),(3,1,'Морские волки',1510,'Россия','Владивосток'),(4,6,'Хабаровцы',1360,'Россия','Хабаровск');
/*!40000 ALTER TABLE `opponent_club` ENABLE KEYS */;
UNLOCK TABLES;

--
-- Table structure for table `opponent_comment`
--

DROP TABLE IF EXISTS `opponent_comment`;
/*!40101 SET @saved_cs_client     = @@character_set_client */;
/*!50503 SET character_set_client = utf8mb4 */;
CREATE TABLE `opponent_comment` (
  `opponent_id` int NOT NULL,
  `comment` varchar(300) DEFAULT NULL,
  PRIMARY KEY (`opponent_id`),
  CONSTRAINT `opponent_comment_ibfk_1` FOREIGN KEY (`opponent_id`) REFERENCES `opponents` (`opponent_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;
/*!40101 SET character_set_client = @saved_cs_client */;

--
-- Dumping data for table `opponent_comment`
--

LOCK TABLES `opponent_comment` WRITE;
/*!40000 ALTER TABLE `opponent_comment` DISABLE KEYS */;
INSERT INTO `opponent_comment` VALUES (1,'В клубе на дубле-шесть я ему чаще проигрываю'),(2,'В обычном формате играет ровно, ничьих много'),(5,'Онлайн-соперник без клубной карточки, в турнире у меня перевес'),(6,'В блице против неё ошибок почти нет');
/*!40000 ALTER TABLE `opponent_comment` ENABLE KEYS */;
UNLOCK TABLES;

--
-- Table structure for table `opponents`
--

DROP TABLE IF EXISTS `opponents`;
/*!40101 SET @saved_cs_client     = @@character_set_client */;
/*!50503 SET character_set_client = utf8mb4 */;
CREATE TABLE `opponents` (
  `opponent_id` int NOT NULL,
  `full_name` varchar(120) NOT NULL,
  `platform` varchar(20) NOT NULL,
  PRIMARY KEY (`opponent_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;
/*!40101 SET character_set_client = @saved_cs_client */;

--
-- Dumping data for table `opponents`
--

LOCK TABLES `opponents` WRITE;
/*!40000 ALTER TABLE `opponents` DISABLE KEYS */;
INSERT INTO `opponents` VALUES (1,'Морозов Павел','club'),(2,'Егорова Нина','club'),(3,'Чен Артём','online'),(4,'Волков Денис','app'),(5,'Сафин Ильяс','online'),(6,'Григорьева Ольга','club');
/*!40000 ALTER TABLE `opponents` ENABLE KEYS */;
UNLOCK TABLES;

--
-- Table structure for table `player_opponents`
--

DROP TABLE IF EXISTS `player_opponents`;
/*!40101 SET @saved_cs_client     = @@character_set_client */;
/*!50503 SET character_set_client = utf8mb4 */;
CREATE TABLE `player_opponents` (
  `player_id` int NOT NULL,
  `opponent_id` int NOT NULL,
  PRIMARY KEY (`player_id`,`opponent_id`),
  KEY `opponent_id` (`opponent_id`),
  CONSTRAINT `player_opponents_ibfk_1` FOREIGN KEY (`player_id`) REFERENCES `players` (`player_id`),
  CONSTRAINT `player_opponents_ibfk_2` FOREIGN KEY (`opponent_id`) REFERENCES `opponents` (`opponent_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;
/*!40101 SET character_set_client = @saved_cs_client */;

--
-- Dumping data for table `player_opponents`
--

LOCK TABLES `player_opponents` WRITE;
/*!40000 ALTER TABLE `player_opponents` DISABLE KEYS */;
INSERT INTO `player_opponents` VALUES (1,1),(1,2),(1,3),(1,4),(1,5),(1,6);
/*!40000 ALTER TABLE `player_opponents` ENABLE KEYS */;
UNLOCK TABLES;

--
-- Table structure for table `players`
--

DROP TABLE IF EXISTS `players`;
/*!40101 SET @saved_cs_client     = @@character_set_client */;
/*!50503 SET character_set_client = utf8mb4 */;
CREATE TABLE `players` (
  `player_id` int NOT NULL,
  `full_name` varchar(120) NOT NULL,
  PRIMARY KEY (`player_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;
/*!40101 SET character_set_client = @saved_cs_client */;

--
-- Dumping data for table `players`
--

LOCK TABLES `players` WRITE;
/*!40000 ALTER TABLE `players` DISABLE KEYS */;
INSERT INTO `players` VALUES (1,'Иванов Матвей');
/*!40000 ALTER TABLE `players` ENABLE KEYS */;
UNLOCK TABLES;

--
-- Table structure for table `starts`
--

DROP TABLE IF EXISTS `starts`;
/*!40101 SET @saved_cs_client     = @@character_set_client */;
/*!50503 SET character_set_client = utf8mb4 */;
CREATE TABLE `starts` (
  `start_id` int NOT NULL,
  `tile_code` varchar(3) NOT NULL,
  `start_name` varchar(80) NOT NULL,
  PRIMARY KEY (`start_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;
/*!40101 SET character_set_client = @saved_cs_client */;

--
-- Dumping data for table `starts`
--

LOCK TABLES `starts` WRITE;
/*!40000 ALTER TABLE `starts` DISABLE KEYS */;
INSERT INTO `starts` VALUES (1,'D6','Дубль-шесть'),(2,'D5','Дубль-пять'),(3,'S65','Шесть-пять'),(4,'D4','Дубль-четыре'),(5,'S64','Шесть-четыре'),(7,'D1','Дубль-один');
/*!40000 ALTER TABLE `starts` ENABLE KEYS */;
UNLOCK TABLES;

--
-- Dumping events for database 'p2_student_demo'
--

--
-- Dumping routines for database 'p2_student_demo'
--
/*!40103 SET TIME_ZONE=@OLD_TIME_ZONE */;

/*!40101 SET SQL_MODE=@OLD_SQL_MODE */;
/*!40014 SET FOREIGN_KEY_CHECKS=@OLD_FOREIGN_KEY_CHECKS */;
/*!40014 SET UNIQUE_CHECKS=@OLD_UNIQUE_CHECKS */;
/*!40101 SET CHARACTER_SET_CLIENT=@OLD_CHARACTER_SET_CLIENT */;
/*!40101 SET CHARACTER_SET_RESULTS=@OLD_CHARACTER_SET_RESULTS */;
/*!40101 SET COLLATION_CONNECTION=@OLD_COLLATION_CONNECTION */;
/*!40111 SET SQL_NOTES=@OLD_SQL_NOTES */;

-- Dump completed on 2026-12-02  5:07:56
