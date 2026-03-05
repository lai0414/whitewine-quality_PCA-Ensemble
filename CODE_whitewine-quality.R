#==========================================================================#
library(clusterSim)
library(psych)
library(dplyr)
library(adabag)       # 提供 boosting()
library(gbm)          # 提供 gbm
library(caret)        # 提供 trainControl 和 gbm 調參
library(mlr)          # XGBoost 框架
library(xgboost)      # XGBoost 底層
library(e1071)        # 提供 tune.randomForest
library(randomForest) # 隨機森林底層


#=====================================================================================
######## Q2 ########
## 基於 winequality-white 資料集，應用主成分分析 (PCA) 進行特徵提取。
## 請展示能解釋超過 90% 變異量所需的主成分。接著，將品質 (quality) 離散化為三個等級：好（>6）、中（=6）、差（<6）。
## 最後，應用 AdaBoost (AB) 與 梯度提升機 (GB) 進行分類（以rating為反應變數，70% 資料作為訓練集）。
## 請推導混淆矩陣、整體準確度，以及測試集中各類別（差、好、中）的準確度以比較效能。

## read data
whitewine_data <-read.csv("winequality-white.csv")

## PCA
white.pca<-prcomp(~., data=whitewine_data[,-12],center=TRUE, scale=TRUE)
summary(white.pca)
plot(white.pca, type="line", main="Scree Plot for whitewine")
print(white.pca$sdev^2) #每個主成分的特徵值 (Eigenvalues)代表該主成分所能解釋的變異量大小

white.rpca <- principal(whitewine_data[,-12],nfactors=8, score=T) #主成分提取
print(white.rpca)
print(white.rpca$loadings) #原始變數與主成分之間的相關性

hist(whitewine_data$quality)
char=0
for (i in 1:nrow(whitewine_data))
{
  if ( whitewine_data[i,12]>6 ) char[i]="good"
  else if( whitewine_data[i,12]==6 ) char[i]="medium"
  else char[i]="bad"
}
whitewine_data$rating=factor(char)
summary(whitewine_data$rating)

 # 建一個新資料集把RC1-BC8作為新變數           #能解釋超過 90% 變異量所需的主成分(RC1-RC8)
whitenew <- data.frame(white.rpca$scores)      #將 PCA 計算出來的「得分（Scores）」轉換成一個新的資料表
whitenew$quality <- whitewine_data$quality     #把原始資料中的 quality 數值（0-10 分）複製到新資料表裡對照
whitenew$rating <- whitewine_data$rating       #把迴圈分好的rating放進資料表
summary(whitenew$rating)            

## Adaboost (AB) ##
set.seed(123)
id <- sample(1:nrow(whitenew), 0.7 * nrow(whitenew))
white_tr <- whitenew[id, ]
white_ts <- whitenew[-id, ]

 # 調參找最佳棵數(從1找到3 (1=40.2=70.3=100))
ntr=c(40,70,100)
acc.white=0
set.seed(123)
for (j in 1:length(ntr))
{
  aboo.white<-boosting(rating~.-quality, white_tr, mfinal=ntr[j], boos=T) 
  white.ab<-predict(aboo.white, white_tr)
  acc.white[j]<- sum( as.numeric(white.ab$class == white_tr$rating) )/ nrow(white_tr)
}
plot(acc.white, xlab="mfinal", ylab="acuracy")
best_j<- which.max(acc.white)
print(best_j) #(1=40.2=70.3=100)

 # 用最佳棵數建模
set.seed(123)
aboo.white_model<-boosting(rating~.-quality, white_tr, mfinal=ntr[best_j], boos=T)  
aboo.white_model$importance #看各個特徵對模型的貢獻程度
 # 訓練
aboo.white_tr<-predict(aboo.white_model, white_tr)                             
aboo.white_tr$confusion
sum( as.numeric(aboo.white_tr$class == white_tr$rating))/ nrow(white_tr)
 # 測試
aboo.white_ts<-predict(aboo.white_model, white_ts)                             
aboo.white_ts$confusion
sum( as.numeric(aboo.white_ts$class == white_ts$rating))/ nrow(white_ts)

## gradient boosting (GB) ##
set.seed(123)
numfolds_gb= trainControl(method ="cv", number =3)
Grid_gb <- expand.grid( n.trees = seq(40,100,20), interaction.depth=c(4,5,6), shrinkage=c(0.01,0.05,0.1), n.minobsinnode=c(10,20,30))
cv_gb.white= caret::train(rating~.-quality, data= white_tr, method="gbm", trControl=numfolds_gb, tuneGrid=Grid_gb,verbose = FALSE)  
#print(cv_gb.white)   #最佳參數組合模型
cv_gb.white$bestTune  #最佳參數組合
 
 # 用最佳參數組合建模
set.seed(123)
gb.white_model<-gbm(rating~.-quality, data=white_tr, n.trees=cv_gb.white$bestTune$n.trees, interaction.depth=cv_gb.white$bestTune$interaction.depth, shrinkage=cv_gb.white$bestTune$shrinkage, n.minobsinnode=cv_gb.white$bestTune$n.minobsinnode)
summary(gb.white_model) #Relative Influence (相對影響力) 顯示各個特徵對模型的貢獻程度
 # 訓練
gb.white_tr <- predict(gb.white_model, newdata= white_tr)  
gb.white_tr <- as.data.frame(gb.white_tr)                                                
colnames(gb.white_tr) <- levels(white_tr$rating)                               
gb.white_tr_labels <- colnames(gb.white_tr)[apply(gb.white_tr, 1, which.max)]   #取得機率最大的類別名稱
table(white_tr$rating, gb.white_tr_labels)
sum(gb.white_tr_labels == white_tr$rating) / nrow(white_tr)               
 # 測試
gb.white_ts <- predict(gb.white_model, newdata= white_ts)
gb.white_ts <- as.data.frame(gb.white_ts)                                                
colnames(gb.white_ts) <- levels(white_ts$rating)                               
gb.white_ts_labels <- colnames(gb.white_ts)[apply(gb.white_ts, 1, which.max)]     
table(white_ts$rating, gb.white_ts_labels)
sum(gb.white_ts_labels == white_ts$rating) / nrow(white_ts)                 

## 建立混淆矩陣 比較AB和GB
target_levels <- c("bad", "medium", "good")                     # 確保類別順序一致
actual_ts <- factor(white_ts$rating, levels = target_levels)
ab_pred_ts <- factor(aboo.white_ts$class, levels = target_levels)  # AdaBoost預測向量
gb_pred_ts <- factor(gb.white_ts_labels, levels = target_levels)   # GB預測向量

ab_eval <- caret::confusionMatrix(ab_pred_ts, actual_ts)
gb_eval <- caret::confusionMatrix(gb_pred_ts, actual_ts)

AB.GB.comparison_table <- data.frame(
  類別指標 = c("整體準確度 (Accuracy)", "差 (bad) recall", "中 (medium) recall", "好 (good) recall"),
  AdaBoost = c(ab_eval$overall["Accuracy"],
               ab_eval$byClass["Class: bad", "Recall"],
               ab_eval$byClass["Class: medium", "Recall"],
               ab_eval$byClass["Class: good", "Recall"]),
  GBM = c(gb_eval$overall["Accuracy"],
          gb_eval$byClass["Class: bad", "Recall"],
          gb_eval$byClass["Class: medium", "Recall"],
          gb_eval$byClass["Class: good", "Recall"])
)

 # 測試集績效對照表
print(AB.GB.comparison_table)

#========================================================================
######## Q3 ########
#	延續第 2 題，保留能解釋 90% 以上變異的主成分。
# 基於這些成分，應用隨機森林 (RF) 與 極限梯度提升 (XGB) 進行回歸分析（反應變數為品質 quality，70% 作為訓練集）。
# 請比較測試集在 RMSE、MAE 與 MAPE 等指標上的表現。

 # 能解釋超過 90% 變異量所需的主成分(RC1-RC8)
 # whitenew <- data.frame(white.rpca$scores)
 # summary(whitenew$rating)

set.seed(123)
id <- sample(1:nrow(whitenew), 0.7 * nrow(whitenew))
white_tr <- whitenew[id, ]
white_ts <- whitenew[-id, ]

## Random Forest for regression ##
mtr=c(4,6,8) 
ntr=c(40,60,80,100)
nod=c(10,20,30) 
set.seed(123)
tune.rf<-tune.randomForest(x=white_tr[,1:8], y=white_tr$quality, mtry=mtr, ntree=ntr, nodesize=nod) 
print(tune.rf$best.model)
print(tune.rf$best.parameters) #最佳參數
 # 用最佳參數建模
set.seed(123)
rf.white_model<-randomForest(quality~.-rating, data=white_tr, mtry=tune.rf$best.parameters$mtry, ntree=tune.rf$best.parameters$ntree, nodesize=tune.rf$best.parameters$nodesize, importance=T, proximity=T, na.action=na.omit)
print(importance(rf.white_model))  # %IncMSE預測精準度 增加的均方誤差百分比數值越高，代表該變數越重要
 # 訓練
rf.white_tr <-predict(rf.white_model, newdata=white_tr)
rf.white_tr.RMSE <- sqrt( mean( (white_tr$quality- rf.white_tr)^2 )) 
rf.white_tr.MAE <- mean(abs(white_tr$quality- rf.white_tr)) 
rf.white_tr.MAPE <- mean(abs((white_tr$quality- rf.white_tr))/white_tr$quality) 
 # 測試
rf.white_ts <-predict(rf.white_model, newdata=white_ts)
rf.white_ts.RMSE <-sqrt( mean( (white_ts$quality- rf.white_ts)^2 )) 
rf.white_ts.MAE <-mean(abs(white_ts$quality- rf.white_ts))
rf.white_ts.MAPE <-mean(abs((white_ts$quality- rf.white_ts))/white_ts$quality)

## XG Boost ##
 # 定義任務
white_trr <- white_tr[, !(names(white_tr) %in% "rating")]
white_tss <- white_ts[, !(names(white_ts) %in% "rating")]
whitewinetr.task = makeRegrTask(data=white_trr, target = "quality")
whitewinets.task = makeRegrTask(data=white_tss, target = "quality")

 
 # 調參學習器規格 初始環境設定
lrn.white <- makeLearner("regr.xgboost",predict.type= "response")
lrn.white$par.vals <- list(booster="gbtree",objective="reg:squarederror",eval_metric="rmse",nrounds=100,verbose=0) #x都是數值所以不用轉換 迴歸設定objective="reg:squarederror"

 # 設定調參搜尋範圍
set.seed(123)
params <- makeParamSet(
  makeIntegerParam("max_depth",lower = 3,upper= 8),
  makeNumericParam("eta",lower = 0.01,upper = 0.05),
  makeNumericParam("gamma",lower = 0.05,upper = 0.1),
  makeNumericParam("lambda",lower= 1,upper = 10),
  makeNumericParam("subsample",lower= 0.5,upper = 1),
  makeNumericParam("colsample_bytree",lower = 0.5,upper = 1)
)
 # 調參找最佳參數
set.seed(123)
mytune <- tuneParams(learner= lrn.white, task = whitewinetr.task, measures = rmse, par.set = params, 
                     show.info = F,resampling = makeResampleDesc("CV",iters=3), 
                     control = makeTuneControlRandom(maxit= 10) 
)
print(mytune$x)  #最佳參數組合
lrn_tune <- setHyperPars(lrn.white,par.vals = mytune$x) #加入最佳參數組合的學習器
 # 用最佳參數組合建模
set.seed(123)
xgb.white_model <- mlr::train(learner = lrn_tune,task = whitewinetr.task)
getFeatureImportance(xgb.white_model)$res  #看各個特徵重要性
 # 訓練
xgb.white_tr <- predict(xgb.white_model,newdata =white_trr)
xgb.white_tr.RMSE <- sqrt(mean((xgb.white_tr$data$truth - xgb.white_tr$data$response)^2)) 
xgb.white_tr.MAE <- mean(abs(xgb.white_tr$data$truth - xgb.white_tr$data$response)) 
xgb.white_tr.MAPE <- mean(abs((xgb.white_tr$data$truth - xgb.white_tr$data$response)/white_trr$quality)) 
 # 測試
xgb.white_ts <- predict(xgb.white_model,newdata =white_tss)
xgb.white_ts.RMSE <- sqrt(mean((xgb.white_ts$data$truth - xgb.white_ts$data$response)^2))
xgb.white_ts.MAE  <- mean(abs(xgb.white_ts$data$truth - xgb.white_ts$data$response))
xgb.white_ts.MAPE <- mean(abs((xgb.white_ts$data$truth - xgb.white_ts$data$response) / white_tss$quality))

## 比較rf和XGB
rf.xgb.comparison_table <- data.frame(
  指標 = c("RMSE", "MAE", "MAPE"),
  RF_TR = c(rf.white_tr.RMSE, rf.white_tr.MAE, rf.white_tr.MAPE),
  RF_TS = c(rf.white_ts.RMSE, rf.white_ts.MAE, rf.white_ts.MAPE),
  XGB_TR = c(xgb.white_tr.RMSE, xgb.white_tr.MAE, xgb.white_tr.MAPE),
  XGB_TS = c(xgb.white_ts.RMSE, xgb.white_ts.MAE, xgb.white_ts.MAPE)
)
 
 # 測試集績效對照表
print(cbind(rf.xgb.comparison_table[1], round(rf.xgb.comparison_table[-1], 4)))