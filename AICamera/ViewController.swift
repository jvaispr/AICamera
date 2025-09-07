//
//  ViewController.swift
//  AICamera
//
//  Created by JPR on 07/07/2025.
//

import UIKit
import AVFoundation
import Vision
import CoreML

class ViewController: UIViewController {
    // MARK: AV Capture
    private let captureSession = AVCaptureSession()
    private var previewLayer: AVCaptureVideoPreviewLayer!
    
    // MARK: Photo Capture
    private let photoOutput = AVCapturePhotoOutput()
    private let captureButton: UIButton = {
        let button = UIButton(type: .system)
        button.setTitle("Capture", for: .normal)
        button.titleLabel?.font = UIFont.systemFont(ofSize: 18, weight: .medium)
        button.backgroundColor = UIColor.white.withAlphaComponent(0.7)
        button.layer.cornerRadius = 5
        return button
    }()
    
    // MARK: Vision / Core ML
    private let mlConfig = MLModelConfiguration()
    private lazy var coreMLModel: MLModel = {
        // Load your ModelTest1.mlmodel here
        do {
            let model = try ModelTest1(configuration: mlConfig)
            return model.model
        } catch {
            fatalError("Failed to load ModelTest1.mlmodel: \(error)")
        }
    }()
    private lazy var visionModel: VNCoreMLModel = {
        do {
            return try VNCoreMLModel(for: coreMLModel)
        } catch {
            fatalError("Could not create VNCoreMLModel: \(error)")
        }
    }()
    
    private lazy var classificationRequest: VNCoreMLRequest = {
        let req = VNCoreMLRequest(model: visionModel) { [weak self] request, error in
            guard let self = self else { return }
            DispatchQueue.main.async { self.scanningIndicator.stopAnimating() }
            
            if let error = error {
                DispatchQueue.main.async {
                    self.detectionLabel.text = "Error: \(error.localizedDescription)"
                }
                return
            }
            
            guard let observations = request.results as? [VNClassificationObservation],
                  let top = observations.first else {
                DispatchQueue.main.async {
                    self.detectionLabel.text = "No result"
                }
                return
            }
            
            let pct = Int(top.confidence * 100)
            DispatchQueue.main.async {
                self.detectionLabel.text = "\(top.identifier) — \(pct)%"
            }
        }
        req.imageCropAndScaleOption = .centerCrop
        return req
    }()
    
    // MARK: UI Elements
    private let bottomPanel: UIView = {
        let v = UIView()
        v.backgroundColor = UIColor.black.withAlphaComponent(0.5)
        return v
    }()
    private let detectionLabel: UILabel = {
        let lbl = UILabel()
        lbl.textColor = .white
        lbl.font = UIFont.systemFont(ofSize: 16, weight: .medium)
        lbl.numberOfLines = 0
        lbl.textAlignment = .center
        return lbl
    }()
    private let scanningIndicator: UIActivityIndicatorView = {
        let spinner = UIActivityIndicatorView(style: .medium)
        spinner.hidesWhenStopped = true
        return spinner
    }()
    
    // MARK: Lifecycle
    override func viewDidLoad() {
        super.viewDidLoad()
        
        setupCaptureSession()
        setupPreviewLayer()
        setupBottomPanel()
        setupCaptureButton()
        
        captureSession.startRunning()
    }
    
    override func viewDidLayoutSubviews() {
        super.viewDidLayoutSubviews()
        previewLayer.frame = view.bounds
    }
    
    // MARK: Setup
    
    private func setupCaptureSession() {
        captureSession.sessionPreset = .high
        
        // Camera input
        guard let cam = AVCaptureDevice.default(.builtInWideAngleCamera,
                                                for: .video,
                                                position: .back),
              let input = try? AVCaptureDeviceInput(device: cam) else {
            fatalError("Unable to access back camera")
        }
        captureSession.addInput(input)
        
        // Live video (not used for inference now)
        let videoOutput = AVCaptureVideoDataOutput()
        videoOutput.setSampleBufferDelegate(self, queue: DispatchQueue(label: "videoQueue"))
        captureSession.addOutput(videoOutput)
        
        // Photo output
        if captureSession.canAddOutput(photoOutput) {
            captureSession.addOutput(photoOutput)
        }
    }
    
    private func setupPreviewLayer() {
        previewLayer = AVCaptureVideoPreviewLayer(session: captureSession)
        previewLayer.videoGravity = .resizeAspectFill
        view.layer.addSublayer(previewLayer)
    }
    
    private func setupCaptureButton() {
        view.addSubview(captureButton)
        captureButton.translatesAutoresizingMaskIntoConstraints = false
        NSLayoutConstraint.activate([
            captureButton.centerXAnchor.constraint(equalTo: view.centerXAnchor),
            captureButton.bottomAnchor.constraint(equalTo: bottomPanel.topAnchor, constant: -16),
            captureButton.widthAnchor.constraint(equalToConstant: 100),
            captureButton.heightAnchor.constraint(equalToConstant: 44)
        ])
        captureButton.addTarget(self, action: #selector(capturePhoto), for: .touchUpInside)
    }
    
    private func setupBottomPanel() {
        view.addSubview(bottomPanel)
        bottomPanel.translatesAutoresizingMaskIntoConstraints = false
        NSLayoutConstraint.activate([
            bottomPanel.leadingAnchor.constraint(equalTo: view.leadingAnchor),
            bottomPanel.trailingAnchor.constraint(equalTo: view.trailingAnchor),
            bottomPanel.bottomAnchor.constraint(equalTo: view.safeAreaLayoutGuide.bottomAnchor),
            bottomPanel.heightAnchor.constraint(equalToConstant: 100)
        ])
        
        bottomPanel.addSubview(scanningIndicator)
        scanningIndicator.translatesAutoresizingMaskIntoConstraints = false
        NSLayoutConstraint.activate([
            scanningIndicator.leadingAnchor.constraint(equalTo: bottomPanel.leadingAnchor, constant: 8),
            scanningIndicator.centerYAnchor.constraint(equalTo: bottomPanel.centerYAnchor),
            scanningIndicator.widthAnchor.constraint(equalToConstant: 20),
            scanningIndicator.heightAnchor.constraint(equalToConstant: 20)
        ])
        
        bottomPanel.addSubview(detectionLabel)
        detectionLabel.translatesAutoresizingMaskIntoConstraints = false
        NSLayoutConstraint.activate([
            detectionLabel.leadingAnchor.constraint(equalTo: scanningIndicator.trailingAnchor, constant: 8),
            detectionLabel.trailingAnchor.constraint(equalTo: bottomPanel.trailingAnchor, constant: -8),
            detectionLabel.centerYAnchor.constraint(equalTo: bottomPanel.centerYAnchor)
        ])
    }
    
    // MARK: Photo Capture
    
    @objc private func capturePhoto() {
        DispatchQueue.main.async {
            self.scanningIndicator.startAnimating()
            self.detectionLabel.text = "Processing..."
        }
        let settings = AVCapturePhotoSettings()
        photoOutput.capturePhoto(with: settings, delegate: self)
    }
}

// MARK: AVCaptureVideoDataOutputSampleBufferDelegate

extension ViewController: AVCaptureVideoDataOutputSampleBufferDelegate {
    // Not used—ML runs on stills only
    func captureOutput(_ output: AVCaptureOutput,
                       didOutput sampleBuffer: CMSampleBuffer,
                       from connection: AVCaptureConnection) { }
}

// MARK: AVCapturePhotoCaptureDelegate

extension ViewController: AVCapturePhotoCaptureDelegate {
    func photoOutput(_ output: AVCapturePhotoOutput,
                     didFinishProcessingPhoto photo: AVCapturePhoto,
                     error: Error?) {
        guard error == nil,
              let data = photo.fileDataRepresentation(),
              let uiImage = UIImage(data: data),
              let cgImage = uiImage.cgImage
        else {
            DispatchQueue.main.async {
                self.scanningIndicator.stopAnimating()
                self.detectionLabel.text = "Capture failed"
            }
            return
        }
        
        // Run your ModelTest1 classifier
        let handler = VNImageRequestHandler(cgImage: cgImage,
                                            orientation: .right,
                                            options: [:])
        DispatchQueue.global(qos: .userInitiated).async {
            do {
                try handler.perform([self.classificationRequest])
            } catch {
                DispatchQueue.main.async {
                    self.scanningIndicator.stopAnimating()
                    self.detectionLabel.text = "Vision error"
                }
                print("Vision error: \(error)")
            }
        }
    }
}
