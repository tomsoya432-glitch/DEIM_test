#!/bin/bash

select_model_type() {
    echo "Select model type:"
    select kind in dfine deim; do
        case $kind in
            dfine|deim)
                echo "You selected model type: $kind"
                MODEL_TYPE=$kind
                break
                ;;
            *)
                echo "Invalid selection. Please try again."
                ;;
        esac
    done
}

select_model_size() {
    echo "Select model size:"
    select size in n s m l x; do
        case $size in
            n|s|m|l|x)
                echo "You selected model size: $size"
                MODEL_SIZE=$size
                break
                ;;
            *)
                echo "Invalid selection. Please try again."
                ;;
        esac
    done
}

ask_save_logs() {
    while true; do
        read -p "Do you want to save logs to a txt file? (y/n): " yn
        case $yn in
            [Yy]* )
                SAVE_LOGS=true
                break
                ;;
            [Nn]* )
                SAVE_LOGS=false
                break
                ;;
            * ) echo "Please answer yes or no." ;;
        esac
    done
}

select_model_type
select_model_size
ask_save_logs

PRESET="${MODEL_TYPE}_hgnetv2_${MODEL_SIZE}_coco"
OUTPUT_DIR="output/${MODEL_TYPE}_hgnetv2_${MODEL_SIZE}_coco"

TRAIN_CMD="CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --master_port=7777 --nproc_per_node=4 train.py --preset $PRESET --use-amp --seed 0 --output-dir $OUTPUT_DIR"

if [ "$SAVE_LOGS" = true ]; then
    LOG_FILE="${MODEL_TYPE}_${MODEL_SIZE}_coco.txt"
    TRAIN_CMD="$TRAIN_CMD &> \"$LOG_FILE\" 2>&1 &"
else
    TRAIN_CMD="$TRAIN_CMD &"
fi

eval $TRAIN_CMD
if [ $? -ne 0 ]; then
    echo "First training failed, restarting with resume option..."
    while true; do
        RESUME_CMD="CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --master_port=7777 --nproc_per_node=4 train.py --preset $PRESET --use-amp --seed 0 --output-dir $OUTPUT_DIR --resume ${OUTPUT_DIR}/last.pth"
        if [ "$SAVE_LOGS" = true ]; then
            LOG_FILE="${MODEL_TYPE}_${MODEL_SIZE}_coco_resume.txt"
            RESUME_CMD="$RESUME_CMD &> \"$LOG_FILE\" 2>&1 &"
        else
            RESUME_CMD="$RESUME_CMD &"
        fi
        eval $RESUME_CMD
        if [ $? -eq 0 ]; then
            break
        fi
    done
fi
